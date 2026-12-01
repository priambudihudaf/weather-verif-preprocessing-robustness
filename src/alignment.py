"""Audit forecast/observation alignment without changing the published estimand."""
from pathlib import Path
from urllib.request import urlopen
import json
import re
import numpy as np
import pandas as pd
import xarray as xr

LEADS = pd.to_timedelta(np.arange(6, 49, 6), unit="h").to_numpy()
MODELS = {"graph1": ("graphcast-gfs_1", "apcp", 1),
          "graph3": ("graphcast-gfs_3", "apcp", 9),
          "hrrr1": ("hrrr_1", "APCP_6hr_acc_fcst", 1),
          "hrrr9": ("hrrr_7_9", "APCP_6hr_acc_fcst", 63),
          "hrrr27": ("hrrr_21_27", "APCP_6hr_acc_fcst", 567)}
STATES = "AK AL AR AZ CA CO CT DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY".split()

def ids(a):
    x = pd.Index(a.station.values.astype(str))
    if x.has_duplicates:
        raise ValueError("Duplicate station identifiers")
    return x

def normalize(a, ensemble):
    a = a.assign_coords(station=ids(a).to_numpy())
    if a.indexes["lead_time"].has_duplicates:
        raise ValueError("Duplicate lead times")
    if not np.issubdtype(a.lead_time.dtype, np.timedelta64):
        a = a.assign_coords(lead_time=pd.to_timedelta(a.lead_time.values, unit="h"))
    if "ens_mem" not in a.dims:
        a = a.expand_dims(ens_mem=[0])
    if a.sizes["ens_mem"] != ensemble:
        raise ValueError("Unexpected ensemble size")
    return a.reindex(lead_time=LEADS)

def station_metadata():
    """Current IEM network metadata; historical raw-ASOS equivalence remains unverified."""
    rows = []
    for state in STATES:
        url = f"https://mesonet.agron.iastate.edu/geojson/network/{state}_ASOS.geojson"
        with urlopen(url, timeout=60) as r:
            features = json.load(r)["features"]
        for feature in features:
            geometry = feature.get("geometry")
            if not geometry or geometry.get("type") != "Point":
                continue
            lon, lat = geometry["coordinates"][:2]
            rows.append((str(feature["properties"]["sid"]), lat, lon))
    result = pd.DataFrame(rows, columns=["station", "latitude", "longitude"]).drop_duplicates()
    # Ambiguous IDs must be resolved rather than silently choosing one.
    metadata = result.loc[~result.station.duplicated(keep=False)].set_index("station")
    # Preserve historical IDs in the forecast/observation archives.
    # PBI is matched to the current IEM ID DJT; this does not establish
    # equivalence with the coordinates in the original raw observations.
    aliases = {"PBI": "DJT"}
    for historical_id, current_id in aliases.items():
        if historical_id not in metadata.index and current_id in metadata.index:
            metadata.loc[historical_id] = metadata.loc[current_id].copy()
    return metadata

def threshold_audit(archive_root, stations, output):
    meta = station_metadata().reindex(stations)
    meta.to_csv(output / "station_metadata.csv")
    valid = meta.notna().all(axis=1)
    result = meta.copy()
    for q in ("0.99", "0.999"):
        with xr.open_dataarray(Path(archive_root) / f"clim_{q}.nc") as grid:
            s = meta.loc[valid]
            lat = xr.DataArray(s.latitude.values, dims="station", coords={"station": s.index.values})
            lon = xr.DataArray(s.longitude.values % 360, dims="station", coords={"station": s.index.values})
            # Match original nearest-neighbour method; current station metadata is provisional.
            values = grid.sel(latitude=lat, longitude=lon, method="nearest")
            result[f"threshold_{q}"] = pd.Series(values.values, index=s.index)
    result.to_csv(output / "station_thresholds_provisional.csv")
    return {"metadata_matched": int(valid.sum()), "stations": len(stations),
            "threshold_099_finite": int(np.isfinite(result["threshold_0.99"]).sum()),
            "threshold_0999_finite": int(np.isfinite(result["threshold_0.999"]).sum()),
            "historical_metadata_verified": False}

def audit(data_root, output):
    root = Path(data_root) / "extracted"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(root / "obs" / "obs.nc") as ds:
        obs = ds.precip.rename({"valid(UTC)": "time"}).load()
    obs = obs.assign_coords(station=ids(obs).to_numpy())
    if obs.indexes["time"].has_duplicates:
        raise ValueError("Duplicate observation timestamps")
    times = pd.DatetimeIndex(obs.time.values)
    if not (times.to_series().diff().dropna() == pd.Timedelta(hours=6)).all():
        raise ValueError("Observation time grid is not regular 6-hourly")
    gs = {}
    hs = {}
    for key, (folder, variable, ens) in MODELS.items():
        paths = sorted((root / folder).glob("*.nc"))
        if not paths:
            raise FileNotFoundError(folder)
        if key.startswith("graph"):
            if len(paths) != 1:
                raise ValueError(f"Expected one GraphCast archive member: {key}")
            ds = xr.open_dataset(paths[0], decode_timedelta=True)
            a = normalize(ds[variable], ens)
            if a.indexes["time"].has_duplicates:
                raise ValueError(f"Duplicate forecast time: {key}")
            gs[key] = (ds, a)
        else:
            mapping = {}
            for path in paths:
                m = re.fullmatch(r"hrrr_(\d{8})_(\d{2})_00\.nc", path.name)
                if not m:
                    raise ValueError(f"Unexpected HRRR filename {path}")
                t = pd.to_datetime("".join(m.groups()), format="%Y%m%d%H")
                if t in mapping:
                    raise ValueError(f"Duplicate HRRR valid time: {key} {t}")
                mapping[t] = path
            hs[key] = mapping
    model_station_sets = {k: set(ids(a)) for k, (_, a) in gs.items()}
    for k, mapping in hs.items():
        with xr.open_dataset(next(iter(mapping.values())), decode_timedelta=True) as ds:
            model_station_sets[k] = set(ids(ds[MODELS[k][1]]))
    stations = sorted(set.intersection(set(ids(obs)), *model_station_sets.values()))
    if not stations:
        raise ValueError("No common station IDs")
    all_times = sorted(set(times).intersection(*[set(pd.DatetimeIndex(a.time.values)) for _, a in gs.values()], *[set(m) for m in hs.values()]))
    if not all_times:
        raise ValueError("No common valid times")
    inventory = [{"dataset": "observations", "stations": len(ids(obs)), "times": len(times)}]
    for k, (_, a) in gs.items():
        inventory.append({"dataset": k, "stations": len(ids(a)), "times": a.sizes["time"]})
    for k, m in hs.items():
        inventory.append({"dataset": k, "stations": len(model_station_sets[k]), "times": len(m)})
    pd.DataFrame(inventory).to_csv(output / "alignment_inventory.csv", index=False)
    pd.DataFrame({"station": stations}).to_csv(output / "common_stations.csv", index=False)
    pd.DataFrame({"valid_time": all_times}).to_csv(output / "common_valid_times.csv", index=False)
    # Audit only: keep original model-specific samples distinct from the stricter
    # all-model station mask. The latter is not silently imposed on reproduction.
    rows = []
    for i, t in enumerate(all_times):
        ob = obs.sel(time=t, station=stations).values
        valid_obs = np.isfinite(ob)
        valid = {}
        for key, (folder, variable, ens) in MODELS.items():
            if key in gs:
                a = gs[key][1].sel(time=t, station=stations)
                arr = a.transpose("station", "lead_time", "ens_mem").values
            else:
                with xr.open_dataset(hs[key][t], decode_timedelta=True) as ds:
                    if "time" in ds and pd.Timestamp(ds.time.values.item() if ds.time.dtype.kind != "M" else ds.time.values) != t:
                        raise ValueError(f"HRRR valid-time mismatch: {key} {t}")
                    if set(ids(ds[variable])) != model_station_sets[key]:
                        raise ValueError(f"HRRR station membership changed: {key} {t}")
                    a = normalize(ds[variable], ens).sel(station=stations)
                    arr = a.transpose("station", "lead_time", "ens_mem").values
            valid[key] = np.isfinite(arr).all(axis=2)
        common = valid_obs[:, None] & np.logical_and.reduce(list(valid.values()))
        for j, lead in enumerate(range(6, 49, 6)):
            row = {"valid_time": t, "lead_hours": lead, "observations_valid": int(valid_obs.sum()),
                   "all_model_common_pairs": int(common[:, j].sum())}
            for k, mask in valid.items():
                row[k + "_pairs"] = int((valid_obs & mask[:, j]).sum())
            rows.append(row)
        if i % 250 == 0:
            print(f"Audited {i+1}/{len(all_times)} valid times", flush=True)
    for ds, _ in gs.values():
        ds.close()
    df = pd.DataFrame(rows)
    df.to_csv(output / "alignment_by_time_lead.csv", index=False)
    summary = df.drop(columns="valid_time").groupby("lead_hours").sum()
    summary.to_csv(output / "alignment_by_lead.csv")
    return stations, {"common_stations": len(stations), "common_valid_times": len(all_times),
                      "positive_common_pairs_each_lead": bool((summary.all_model_common_pairs > 0).all())}
