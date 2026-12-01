"""Stage 04: recover IEM one-minute observations and reconstruct the published obs.nc.

Original method: download_data/download_obs.ipynb and
data_preprocessing/preprocess_obs.ipynb, Loveday & Hertneky (2026).
No simulated missing data, imputation, or alternate QC is applied here.
"""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from datetime import datetime, timezone
import gzip
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
import numpy as np
import pandas as pd
import xarray as xr

ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py"
OBS_MD5 = "9a96c5728ecc1846208aef5dd7edc5f6"
VERSION = "archive-matched-right-right-v2"
COLS = ["station", "valid(UTC)", "precip", "lat", "lon"]
ALIASES = {"PBI": "DJT"}
ATOL_MM = 1e-6


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def hash_file(path, algorithm="sha256", decompress=False):
    h = hashlib.new(algorithm)
    opener = gzip.open if decompress else open
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_reference(archive_root, local_root):
    """Only obs.zip is needed; do not extract the large forecast archives again."""
    archive = Path(archive_root) / "obs.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Existing Zenodo archive required: {archive}")
    if hash_file(archive, "md5") != OBS_MD5:
        raise ValueError("obs.zip does not match the published Zenodo checksum")
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    target = local_root / "obs.nc"
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if Path(m.filename).name == "obs.nc"]
        if len(members) != 1:
            raise ValueError("Expected one obs.nc archive member")
        with z.open(members[0]) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    with xr.open_dataset(target) as ds:
        obs = ds.precip.transpose("station", "valid(UTC)").load()
    obs = obs.assign_coords(station=obs.station.values.astype(str))
    if obs.indexes["station"].has_duplicates or obs.indexes["valid(UTC)"].has_duplicates:
        raise ValueError("Duplicate reference coordinates")
    return obs


def request_url(station):
    # Match the original notebook's request, including its exact end timestamp.
    params = [("station", station), ("tz", "UTC"),
              ("year1", 2022), ("month1", 1), ("day1", 1), ("hour1", 0), ("minute1", 0),
              ("year2", 2024), ("month2", 9), ("day2", 1), ("hour2", 23), ("minute2", 59),
              ("vars", "ptype"), ("vars", "precip"), ("sample", "1min"),
              ("what", "view"), ("delim", "comma"), ("gis", "yes")]
    return ENDPOINT + "?" + urlencode(params)


def read_raw(path):
    # Preserve the original response, including ptype, on disk. Read only the
    # necessary columns into memory. Reject unexpected tokens, never coerce them.
    df = pd.read_csv(path, compression="gzip", usecols=COLS,
                     dtype={"station": str, "precip": str}, keep_default_na=False)
    if df.empty:
        return df
    df["precip"] = df.precip.replace("M", np.nan).astype(float)
    df["valid(UTC)"] = pd.to_datetime(df["valid(UTC)"], errors="raise")
    if df["valid(UTC)"].dt.tz is not None:
        df["valid(UTC)"] = df["valid(UTC)"].dt.tz_convert("UTC").dt.tz_localize(None)
    if df["valid(UTC)"].isna().any():
        raise ValueError("Missing minute timestamps")
    if not df["valid(UTC)"].between("2022-01-01", "2024-09-01 23:59:00").all():
        raise ValueError("Minute timestamps outside original request")
    return df


def get_raw(station, raw_root, attempts=3):
    raw_root = Path(raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    path = raw_root / f"{station}.csv.gz"
    manifest_path = raw_root / f"{station}.json"
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["station"] != station or hash_file(path, decompress=True) != manifest["response_sha256"]:
            raise ValueError(f"Raw cache checksum or station mismatch: {station}")
        return path, manifest
    if path.exists() or manifest_path.exists():
        raise ValueError(f"Incomplete cache pair for {station}; inspect before deleting or replacing it")

    # The legacy identifier is tried first. A documented alias is tried only
    # when the original request returns no rows or HTTP 400/404/422. Network failures
    # are not grounds to switch identifiers.
    candidates = [station] + ([ALIASES[station]] if station in ALIASES else [])
    failures = []
    for candidate in candidates:
        uri = request_url(candidate)
        no_data = False
        for attempt in range(attempts):
            try:
                with tempfile.TemporaryDirectory() as td:
                    temp = Path(td) / "response.csv.gz"
                    digest = hashlib.sha256()
                    with urlopen(Request(uri, headers={"User-Agent": "weather-verif-research/1.0"}), timeout=300) as response:
                        expected = response.headers.get("Content-Length")
                        size = 0
                        with gzip.open(temp, "wb", compresslevel=4) as dst:
                            for block in iter(lambda: response.read(1024 * 1024), b""):
                                digest.update(block)
                                size += len(block)
                                dst.write(block)
                        if expected is not None and size != int(expected):
                            raise IOError("Incomplete HTTP response")
                    df = read_raw(temp)
                    if df.empty:
                        no_data = True
                        failures.append(f"{candidate}: empty response")
                        break
                    response_ids = sorted(df.station.unique().tolist())
                    if not set(response_ids).issubset({station, candidate}):
                        raise ValueError(f"Unexpected source station(s): {response_ids}")
                    manifest = {"station": station, "requested_station": candidate,
                                "response_station_ids": response_ids, "url": uri,
                                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                                "response_sha256": digest.hexdigest(),
                                "response_bytes": size, "compressed_bytes": temp.stat().st_size,
                                "rows": len(df), "alias_used": candidate != station}
                    part = path.with_suffix(".gz.part")
                    shutil.copyfile(temp, part)
                    part.replace(path)
                    atomic_json(manifest_path, manifest)
                    return path, manifest
            except HTTPError as exc:
                if exc.code in (400, 404, 422):
                    no_data = True
                    failures.append(f"{candidate}: HTTP {exc.code}")
                    break
                failures.append(f"{candidate}: {exc}")
            except Exception as exc:
                failures.append(f"{candidate}: {type(exc).__name__}: {exc}")
            if attempt + 1 < attempts:
                time.sleep(5 * (2 ** attempt))
        if not no_data:
            break
    raise RuntimeError("; ".join(failures))


def aggregate_original(df, times):
    """Match the archived obs.nc convention confirmed on four pilot stations.

    The public download notebook omits label/closed (pandas left defaults).
    The archived data instead match right-labelled, right-closed bins in the
    diagnostic pilot. Full archive equivalence remains subject to audit.
    """
    p = pd.Series(df.precip.to_numpy(float) * 25.4,
                  index=pd.DatetimeIndex(df["valid(UTC)"]), name="precip")
    # Deliberately retain any negative values, duplicates and source ordering:
    # the original code did not apply additional corrections.
    qc = p.mask(p >= 38.0)
    resampler = qc.resample("6h", label="right", closed="right")
    values = resampler.sum(min_count=300).mask(lambda x: x >= 840.0)
    counts = resampler.count().reindex(times, fill_value=0)
    raw_counts = p.resample("6h", label="right", closed="right").count().reindex(times, fill_value=0)
    row_counts = p.resample("6h", label="right", closed="right").size().reindex(times, fill_value=0)
    sums = resampler.sum(min_count=1).reindex(times)
    return {"precip": values.reindex(times).to_numpy(float),
            "valid_rows_after_qc": counts.to_numpy(np.int32),
            "valid_rows_before_qc": raw_counts.to_numpy(np.int32),
            "raw_rows": row_counts.to_numpy(np.int32),
            "sum_before_6h_limit_mm": sums.to_numpy(float)}


def self_test():
    t = pd.date_range("2022-01-01 00:01", periods=720, freq="min")
    x = np.zeros(720)
    x[:60] = np.nan
    x[60] = 0.1
    x[360:421] = np.nan
    df = pd.DataFrame({"valid(UTC)": t, "precip": x})
    times = pd.date_range("2022-01-01 06:00", periods=2, freq="6h")
    out = aggregate_original(df, times)
    assert out["valid_rows_after_qc"].tolist() == [300, 299]
    np.testing.assert_allclose(out["precip"], [2.54, np.nan], equal_nan=True)
    df.loc[60, "precip"] = 2.0  # above 38 mm
    out = aggregate_original(df, times)
    assert np.isnan(out["precip"]).all()
    df["precip"] = 0.1  # 914.4 mm per 6h, rejected at 840 mm
    assert np.isnan(aggregate_original(df, times)["precip"]).all()
    # A value exactly on the boundary belongs to the interval ending there.
    df["precip"] = 0.0
    df.loc[359, "precip"] = 0.1
    np.testing.assert_allclose(aggregate_original(df, times)["precip"], [2.54, 0.0])
    return {"original_aggregation_boundary_tests": "passed"}


def audit_station(station, df, manifest, original, times):
    arrays = aggregate_original(df, times)
    recon = arrays["precip"]
    a, b = np.isfinite(original), np.isfinite(recon)
    both = a & b
    delta = recon[both] - original[both]
    equal = np.isclose(original, recon, rtol=0, atol=ATOL_MM, equal_nan=True)
    first = df.iloc[0]
    lat, lon = float(first.lat), float(first.lon)
    if not np.isfinite([lat, lon]).all():
        raise ValueError("Invalid first-row source coordinates")
    stats = {"station": station, "status": "ok", "source_station": manifest["requested_station"],
             "response_station_ids": ",".join(manifest["response_station_ids"]),
             "alias_used": manifest["alias_used"], "latitude": lat, "longitude": lon,
             "coordinate_pairs_in_response": int(df[["lat", "lon"]].drop_duplicates().shape[0]),
             "raw_rows": len(df), "duplicate_minute_rows": int(df["valid(UTC)"].duplicated().sum()),
             "off_minute_rows": int((df["valid(UTC)"].dt.second != 0).sum()),
             "first_minute": str(df["valid(UTC)"].min()), "last_minute": str(df["valid(UTC)"].max()),
             "raw_negative_precip_rows": int((df.precip < 0).sum()),
             "minute_qc_rejected": int((df.precip * 25.4 >= 38).sum()),
             "six_hour_qc_rejected": int(((arrays["sum_before_6h_limit_mm"] >= 840) &
                                        (arrays["valid_rows_after_qc"] >= 300)).sum()),
             "reference_valid": int(a.sum()), "reconstructed_valid": int(b.sum()),
             "both_valid": int(both.sum()), "reference_only": int((a & ~b).sum()),
             "reconstructed_only": int((~a & b).sum()),
             "value_mismatch": int((both & ~equal).sum()), "all_cell_mismatch": int((~equal).sum()),
             "absolute_error_sum_mm": float(np.abs(delta).sum()),
             "max_abs_error_mm": float(np.abs(delta).max()) if len(delta) else None,
             "response_sha256": manifest["response_sha256"],
             "compressed_bytes": manifest["compressed_bytes"]}
    examples = []
    for i in np.flatnonzero(~equal)[:10]:
        examples.append({"station": station, "valid_time": str(times[i]),
                         "reference_mm": float(original[i]) if a[i] else None,
                         "reconstructed_mm": float(recon[i]) if b[i] else None,
                         "valid_rows_after_qc": int(arrays["valid_rows_after_qc"][i])})
    return arrays, stats, examples


def pilot_stations(obs):
    # Deterministic diagnostic subset, not used as an inferential sample.
    wet = str(obs.max("valid(UTC)", skipna=True).idxmax("station").item())
    ids = sorted(obs.station.values.tolist())
    picks = [s for s in ["PBI", wet, ids[0], ids[len(ids)//2], ids[-1]] if s in ids]
    return list(dict.fromkeys(picks))


def run_reconstruction(obs, raw_root, output, mode="pilot", delay_seconds=1):
    if mode not in ("pilot", "full"):
        raise ValueError("mode must be pilot or full")
    output, raw_root = Path(output), Path(raw_root)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "station_checkpoints" / VERSION
    checkpoints.mkdir(parents=True, exist_ok=True)
    times = pd.DatetimeIndex(obs["valid(UTC)"].values)
    stations = pilot_stations(obs) if mode == "pilot" else obs.station.values.tolist()
    rows, examples, values = [], [], []
    keys = ["precip", "valid_rows_after_qc", "valid_rows_before_qc", "raw_rows", "sum_before_6h_limit_mm"]
    for i, station in enumerate(stations):
        checkpoint = checkpoints / f"{station}.json"
        npz = checkpoints / f"{station}.npz"
        try:
            if checkpoint.exists() and npz.exists():
                record = json.loads(checkpoint.read_text())
                raw = raw_root / f"{station}.csv.gz"
                sidecar = raw_root / f"{station}.json"
                if (record["version"] != VERSION or record["reference_md5"] != OBS_MD5
                    or not raw.exists() or not sidecar.exists()
                    or raw.stat().st_size != record["stats"]["compressed_bytes"]
                    or json.loads(sidecar.read_text())["response_sha256"] != record["stats"]["response_sha256"]
                    or hash_file(npz) != record["checkpoint_sha256"]):
                    raise ValueError("Checkpoint provenance mismatch; inspect cache")
                with np.load(npz) as data:
                    arrays = {k: data[k] for k in keys}
                stats, sample = record["stats"], record["examples"]
            else:
                path, manifest = get_raw(station, raw_root)
                df = read_raw(path)
                if df.empty:
                    raise ValueError("No minute records")
                arrays, stats, sample = audit_station(station, df, manifest,
                    obs.sel(station=station).values, times)
                tmp = npz.with_suffix(".npz.part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **arrays)
                tmp.replace(npz)
                atomic_json(checkpoint, {"version": VERSION, "reference_md5": OBS_MD5,
                    "checkpoint_sha256": hash_file(npz), "stats": stats, "examples": sample})
                time.sleep(delay_seconds)
            rows.append(stats)
            examples.extend(sample)
            values.append((station, arrays))
        except Exception as exc:
            rows.append({"station": station, "status": "failed", "error": str(exc)})
            time.sleep(delay_seconds)
        print(f"{i+1}/{len(stations)} {station}: {rows[-1]['status']}", flush=True)
        if (i+1) % 10 == 0 or i+1 == len(stations):
            pd.DataFrame(rows).to_csv(output / "station_reconstruction_audit.csv", index=False)
    audit = pd.DataFrame(rows)
    pd.DataFrame(examples, columns=["station", "valid_time", "reference_mm",
        "reconstructed_mm", "valid_rows_after_qc"]).to_csv(output / "mismatch_examples.csv", index=False)
    ok = audit[audit.status == "ok"]
    if values:
        coords = {"station": [s for s, _ in values], "valid(UTC)": times}
        ds = xr.Dataset({k: (("station", "valid(UTC)"), np.stack([a[k] for _, a in values]))
                         for k in keys}, coords=coords)
        ds["precip"].attrs["units"] = "mm"
        ds.attrs["aggregation_label"] = "right"
        ds.attrs["aggregation_closed"] = "right"
        ds.attrs["reconstruction_version"] = VERSION
        ds.attrs["note"] = "Only successfully retrieved stations; failed stations listed in audit."
        ds.to_netcdf(output / "reconstructed_obs.nc")
        ok[["station", "source_station", "latitude", "longitude", "alias_used",
            "coordinate_pairs_in_response"]].to_csv(output / "source_station_metadata.csv", index=False)
    totals = {k: int(ok[k].sum()) if k in ok else 0 for k in
              ["reference_valid", "reconstructed_valid", "both_valid", "reference_only",
               "reconstructed_only", "value_mismatch", "all_cell_mismatch",
               "raw_rows", "duplicate_minute_rows", "minute_qc_rejected", "six_hour_qc_rejected",
               "compressed_bytes"]}
    complete = len(ok) == len(stations) and mode == "full"
    summary = {**self_test(), "mode": mode, "reference_stations": int(obs.sizes["station"]),
               "reference_times": len(times), "requested_stations": len(stations),
               "aggregation_label": "right", "aggregation_closed": "right",
               "reconstruction_version": VERSION,
               "successful_stations": len(ok), "failed_stations": len(stations)-len(ok),
               **totals, "compared_cells": int(len(ok)*len(times)),
               "match_fraction": 1 - totals["all_cell_mismatch"]/(len(ok)*len(times)) if len(ok) else None,
               "mae_mm_on_both_valid": float(ok.absolute_error_sum_mm.sum()/totals["both_valid"])
                    if totals["both_valid"] else None,
               "full_station_coverage": complete, "comparison_tolerance_mm": ATOL_MM,
               "full_observation_reconstruction_passed": bool(complete and totals["all_cell_mismatch"] == 0),
               "historical_metadata_verified": False,
               "note": "Current IEM retrieval can differ from original archive vintage; mismatches are not repaired."}
    atomic_json(output / "reconstruction_summary.json", summary)
    return audit, summary
