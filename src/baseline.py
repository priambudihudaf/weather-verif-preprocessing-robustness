"""Reproduce the published CRPS family with explicit provenance and parity checks.

Reference: Loveday & Hertneky (2026), original analysis, weights and
generate_figures notebooks. Fast ECDF implementation is validated against
scores==2.5.0 before running. Historical station metadata remains provisional.
"""
from contextlib import ExitStack
from pathlib import Path
import json
import re
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scores.probability import crps_for_ensemble, tail_tw_crps_for_ensemble
from scores.processing import aggregate
from scores.stats import statistical_tests
from .alignment import LEADS, MODELS, ids, normalize, station_metadata

METRICS = ("crps", "twcrps_099", "twcrps_0999")
PAIRS = (("graph1", "hrrr1"), ("graph1", "hrrr9"), ("graph3", "hrrr27"))
HOURS = np.arange(6, 49, 6)


def official(x, y, q=None):
    """Original scoring API, for small parity tests and partial ensembles."""
    f = xr.DataArray(x, dims=("case", "ens_mem"))
    o = xr.DataArray(y, dims="case")
    if q is None:
        v = crps_for_ensemble(f, o, ensemble_member_dim="ens_mem",
                              method="ecdf", preserve_dims=["case"])
    else:
        v = tail_tw_crps_for_ensemble(f, o, ensemble_member_dim="ens_mem",
                                      threshold=xr.DataArray(q, dims="case"),
                                      tail="upper", method="ecdf", preserve_dims=["case"])
    return np.asarray(v.values)


def sorted_ecdf(x, y, q=None):
    """Fast, exact ECDF CRPS for complete finite ensembles, x sorted by member."""
    if q is not None:
        x = np.maximum(x, q[:, None])
        y = np.maximum(y, q)
    m = x.shape[1]
    coefficient = (2 * np.arange(m, dtype=float) + 1 - m) / (m * m)
    return np.mean(np.abs(x - y[:, None]), axis=1) - x @ coefficient


def score_matrix(x, y, qs):
    """Return metric x station scores. Partial ensembles go through original API."""
    n = np.isfinite(x).sum(axis=1)
    complete = (n == x.shape[1]) & np.isfinite(y)
    partial = (n > 0) & (n < x.shape[1]) & np.isfinite(y)
    out = np.full((3, len(y)), np.nan)
    s = np.sort(x[complete].astype(np.float64), axis=1)
    out[0, complete] = sorted_ecdf(s, y[complete])
    for i, q in enumerate(qs, start=1):
        out[i, complete] = sorted_ecdf(s, y[complete], q[complete])
    if partial.any():
        out[0, partial] = official(x[partial], y[partial])
        for i, q in enumerate(qs, start=1):
            out[i, partial] = official(x[partial], y[partial], q[partial])
    return out


def weighted_components(v, w):
    valid = np.isfinite(v)
    return float(np.sum(np.where(valid, v, 0) * w)), float(np.sum(w[valid]))


def density_kernel(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    a = (np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :])
         * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2)
    distance = np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))
    return np.exp(-(distance / 0.75) ** 2)


def density_weights(kernel, valid):
    """Original inverse density, normalized to mean one over valid stations."""
    w = np.zeros(len(valid), dtype=float)
    if valid.any():
        density = kernel[np.ix_(valid, valid)].sum(axis=1)
        raw = 1 / density
        w[valid] = raw * valid.sum() / raw.sum()
    return w


def self_test():
    rng = np.random.default_rng(20261201)
    max_error = 0.0
    for m in (1, 9, 63, 567):
        x = rng.gamma(1.5, 3, size=(5, m))
        y = rng.gamma(1.5, 3, size=5)
        q = np.linspace(1, 10, 5)
        for threshold in (None, q):
            fast = sorted_ecdf(np.sort(x, axis=1), y, threshold)
            expected = official(x, y, threshold)
            np.testing.assert_allclose(fast, expected, atol=1e-8, rtol=1e-8)
            max_error = max(max_error, float(np.max(np.abs(fast - expected))))
    # Confirm streamed weighted means follow the original library's reduction.
    v = np.array([1., 3., np.nan, 9.])
    w = np.array([0.5, 2., 5., 0.])
    a, b = weighted_components(v, w)
    expected = aggregate(xr.DataArray(v, dims="station"), reduce_dims=["station"],
                         weights=xr.DataArray(w, dims="station"))
    np.testing.assert_allclose(a / b, expected.values, atol=1e-12)
    # Density weights agree with the original inverse-density equation.
    kernel = density_kernel(np.array([35., 35., 45.]), np.array([-80., -80., -90.]))
    np.testing.assert_allclose(density_weights(kernel, np.array([True, True, True])),
                               [0.75, 0.75, 1.5], atol=1e-10)
    return {"synthetic_crps_max_absolute_error": max_error,
            "synthetic_weighted_aggregation_passed": True,
            "synthetic_density_weights_passed": True}


def metadata_and_thresholds(archive_root, stations, graph1, output, alignment_output=None):
    """Use saved IEM metadata if available, otherwise fetch it automatically.

    Include every station used by the original models, not only the 797
    common-station diagnostic subset. Compare mapped grid coordinates with
    archived GraphCast point coordinates; they do not prove raw coordinates.
    """
    saved = Path(alignment_output) / "station_metadata.csv" if alignment_output else None
    if saved is not None and saved.exists():
        meta = pd.read_csv(saved, dtype={"station": str}).set_index("station")
        meta = meta[["latitude", "longitude"]].reindex(stations)
    else:
        meta = pd.DataFrame(index=stations, columns=["latitude", "longitude"], dtype=float)
    missing = meta.isna().any(axis=1)
    if missing.any():
        fresh = station_metadata().reindex(meta.index[missing])
        meta.loc[missing, ["latitude", "longitude"]] = fresh[["latitude", "longitude"]]
    if meta.isna().any(axis=1).any():
        raise ValueError(f"Unmatched station metadata: {meta.index[meta.isna().any(axis=1)].tolist()}")
    meta.index.name = "station"
    lat = xr.DataArray(meta.latitude.to_numpy(float), dims="station", coords={"station": stations})
    lon = xr.DataArray(meta.longitude.to_numpy(float) % 360, dims="station", coords={"station": stations})
    thresholds = []
    kernels = []
    for label in ("0.99", "0.999"):
        with xr.open_dataarray(Path(archive_root) / f"clim_{label}.nc") as grid:
            point = grid.sel(latitude=lat, longitude=lon, method="nearest").load()
            q = point.transpose("station").values.astype(float)
            if not np.isfinite(q).all():
                raise ValueError(f"Nonfinite climatological threshold {label}")
            thresholds.append(q)
            # Original HRRR threshold-weighted score acquires latitude/longitude
            # from the station-selected climatology; density notebook reads
            # these coordinates. Keep this choice explicit.
            glat = point.latitude.values
            glon = point.longitude.values
            kernels.append(density_kernel(glat, glon))
            meta[f"threshold_{label}"] = q
            meta[f"grid_latitude_{label}"] = glat
            meta[f"grid_longitude_{label}"] = glon
    compared = graph1.reindex(station=stations)
    if "latitude" in compared.coords and "longitude" in compared.coords:
        glat = compared.latitude.values
        glon = compared.longitude.values % 360
        meta["archive_graph_latitude"] = glat
        meta["archive_graph_longitude"] = glon
        comparable = np.isfinite(glat) & np.isfinite(glon)
        same = np.isclose(glat, meta["grid_latitude_0.99"]) & np.isclose(glon, meta["grid_longitude_0.99"])
        meta["archive_grid_match"] = np.where(comparable, same, np.nan)
        match_count = int((same & comparable).sum())
        compare_count = int(comparable.sum())
    else:
        match_count = compare_count = 0
    meta.to_csv(Path(output) / "baseline_station_metadata.csv")
    report = {"station_metadata_count": len(meta),
              "archived_graph_grid_comparable": compare_count,
              "archived_graph_grid_matches": match_count,
              "historical_metadata_verified": False,
              "density_coordinates": "nearest climatological grid coordinates",
              "threshold_units": "original archived numerical values (mm convention)"}
    return thresholds, kernels, report


def _read_model(ds, key, stations):
    _, var, ens = MODELS[key]
    a = normalize(ds[var], ens).reindex(station=stations)
    values = a.transpose("station", "lead_time", "ens_mem").values
    if key.startswith("graph"):
        values = np.maximum(values * 1000, 0)
    return values


def run_baseline(data_root, archive_root, output, alignment_output=None, max_times=None):
    """Reproduce CRPS, twCRPS and the three published pair comparisons.

    max_times is only a smoke test; default processes every matching valid time.
    No station intersection mask is imposed on individual model scores.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    root = Path(data_root) / "extracted"
    checks = self_test()
    with xr.open_dataset(root / "obs" / "obs.nc") as ds:
        obs = ds.precip.rename({"valid(UTC)": "time"}).load()
    obs = obs.assign_coords(station=ids(obs).to_numpy())
    hs = {}
    graph_paths = {}
    station_sets = []
    for key, (folder, var, _) in MODELS.items():
        paths = sorted((root / folder).glob("*.nc"))
        if not paths:
            raise FileNotFoundError(folder)
        with xr.open_dataset(paths[0], decode_timedelta=True) as ds:
            station_sets.append(set(ids(ds[var])))
        if key.startswith("graph"):
            if len(paths) != 1:
                raise ValueError(f"Unexpected GraphCast files: {key}")
            graph_paths[key] = paths[0]
        else:
            mapping = {}
            for p in paths:
                match = re.fullmatch(r"hrrr_(\d{8})_(\d{2})_00\.nc", p.name)
                if not match:
                    raise ValueError(p.name)
                t = pd.to_datetime("".join(match.groups()), format="%Y%m%d%H")
                if t in mapping:
                    raise ValueError(f"Duplicate valid time {key}: {t}")
                mapping[t] = p
            hs[key] = mapping
    stations = sorted(set.union(*station_sets).intersection(ids(obs)))
    obs = obs.sel(station=stations)
    rows = []
    with ExitStack() as stack:
        graphs = {k: stack.enter_context(xr.open_dataset(p, decode_timedelta=True))
                  for k, p in graph_paths.items()}
        g1 = graphs["graph1"].apcp.assign_coords(station=ids(graphs["graph1"].apcp).to_numpy())
        qs, kernels, metadata_report = metadata_and_thresholds(archive_root, stations, g1,
                                                                output, alignment_output)
        times = sorted(set(pd.DatetimeIndex(obs.time.values)).intersection(
            *[set(pd.DatetimeIndex(ds.time.values)) for ds in graphs.values()],
            *[set(m) for m in hs.values()]))
        if max_times is not None:
            times = times[:max_times]
        if not times:
            raise ValueError("No matching valid times")
        actual_parity = False
        active_leads = 0
        for i, t in enumerate(times):
            y = obs.sel(time=t).values.astype(float)
            arrays = {k: _read_model(ds.sel(time=t), k, stations) for k, ds in graphs.items()}
            for k, mapping in hs.items():
                with xr.open_dataset(mapping[t], decode_timedelta=True) as ds:
                    arrays[k] = _read_model(ds, k, stations)
            # Published matching is time x lead availability across models.
            # Do NOT require the same station to be valid for all five models.
            available = np.logical_and.reduce([np.isfinite(a).any(axis=(0, 2)) for a in arrays.values()])
            for j in np.flatnonzero(available):
                active_leads += 1
                scores = {k: score_matrix(a[:, j, :], y, qs) for k, a in arrays.items()}
                if not actual_parity:
                    for k, a in arrays.items():
                        x = a[:, j, :]
                        sample = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(y))[:3]
                        if len(sample):
                            for m, q in enumerate((None, *qs)):
                                expected = official(x[sample], y[sample], None if q is None else q[sample])
                                np.testing.assert_allclose(scores[k][m, sample], expected, rtol=1e-7, atol=1e-7)
                    actual_parity = True
                w99 = density_weights(kernels[0], np.isfinite(scores["hrrr27"][1]))
                w999 = density_weights(kernels[1], np.isfinite(scores["hrrr27"][2]))
                for m, metric in enumerate(METRICS):
                    w = w999 if m == 2 else w99
                    for k, score in scores.items():
                        num, den = weighted_components(score[m], w)
                        rows.append((t, int(HOURS[j]), metric, k, num, den,
                                     int(np.isfinite(score[m]).sum())))
            if i % 100 == 0:
                print(f"Processed {i+1}/{len(times)} valid times; active time-leads={active_leads}", flush=True)
    if not rows:
        raise ValueError("No valid time-lead combinations")
    table = pd.DataFrame(rows, columns=["valid_time", "lead_hours", "metric", "model",
                                       "weighted_sum", "weight_sum", "valid_pairs"])
    table["station_mean"] = table.weighted_sum / table.weight_sum.replace(0, np.nan)
    table.to_csv(output / "baseline_time_lead.csv", index=False)
    agg = table.groupby(["metric", "model", "lead_hours"], as_index=False)[
        ["weighted_sum", "weight_sum", "valid_pairs"]].sum()
    agg["mean_score"] = agg.weighted_sum / agg.weight_sum.replace(0, np.nan)
    agg.to_csv(output / "baseline_scores.csv", index=False)
    summary = {**checks, **metadata_report, "actual_data_score_parity_test_passed": actual_parity,
               "processed_valid_times": len(times), "active_time_leads": active_leads,
               "model_station_union_with_observations": len(stations), "full_run": max_times is None,
               "mask": "original all-model time/lead availability; model-specific station support",
               "exact_publication_reproduction_verified": False,
               "scope": "CRPS and two twCRPS thresholds; not Brier or potential CRPS"}
    (output / "baseline_scoring_checkpoint.json").write_text(json.dumps(summary, indent=2))
    comparisons = calculate_comparisons(table, times) if max_times is None else pd.DataFrame()
    if max_times is None:
        comparisons.to_csv(output / "baseline_diebold_mariano.csv", index=False)
    (output / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    return agg, comparisons, summary


def calculate_comparisons(table, times):
    """Calculate published DM comparisons from saved per-time score aggregates."""
    comparisons = []
    for metric in METRICS:
        sub = table.loc[table.metric == metric]
        for g, h in PAIRS:
            pivot = sub.pivot(index=["valid_time", "lead_hours"], columns="model", values="station_mean")
            diff = (pivot[g] - pivot[h]).unstack("lead_hours").reindex(index=times, columns=HOURS)
            arr = xr.DataArray(diff.to_numpy().T, dims=("lead_time", "time"),
                coords={"lead_time": HOURS, "time": ("time", diff.index.to_numpy()), "h": ("lead_time", np.arange(1, 9))})
            dm = statistical_tests.diebold_mariano(arr, "lead_time", "h", confidence_level=0.99)
            for j, lead in enumerate(HOURS):
                row = {"metric": metric, "comparison": f"{g}_minus_{h}", "lead_hours": int(lead),
                       "paired_times": int(diff[lead].count())}
                for col in ("mean", "ci_lower", "ci_upper"):
                    row[col] = float(dm[col].isel(lead_time=j).values)
                comparisons.append(row)
    return pd.DataFrame(comparisons)


def resume_baseline(output, alignment_output):
    """Recover full-run statistical summaries without recalculating forecasts."""
    output, alignment_output = Path(output), Path(alignment_output)
    table = pd.read_csv(output / "baseline_time_lead.csv", parse_dates=["valid_time"])
    times = pd.DatetimeIndex(pd.read_csv(alignment_output / "common_valid_times.csv",
                                       parse_dates=["valid_time"])["valid_time"])
    if times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Alignment time index must be sorted and unique")
    if not table.valid_time.isin(times).all():
        raise ValueError("Saved score timestamps outside alignment time index")
    keys = ["valid_time", "lead_hours", "metric", "model"]
    if table.duplicated(keys).any():
        raise ValueError("Duplicate saved score rows")
    if set(table.metric) != set(METRICS) or set(table.model) != set(MODELS):
        raise ValueError("Incomplete saved model or metric coverage")
    if set(table.lead_hours) != set(HOURS):
        raise ValueError("Incomplete lead time coverage")
    if not (table.groupby(keys[:2]).size() == len(METRICS) * len(MODELS)).all():
        raise ValueError("Incomplete time-lead groups")
    scores = table.groupby(["metric", "model", "lead_hours"], as_index=False)[
        ["weighted_sum", "weight_sum", "valid_pairs"]].sum()
    scores["mean_score"] = scores.weighted_sum / scores.weight_sum.replace(0, np.nan)
    comparisons = calculate_comparisons(table, times)
    comparisons.to_csv(output / "baseline_diebold_mariano.csv", index=False)
    scores.to_csv(output / "baseline_scores.csv", index=False)
    summary_path = output / "baseline_summary.json"
    checkpoint = output / "baseline_scoring_checkpoint.json"
    summary = json.loads(checkpoint.read_text()) if checkpoint.exists() else {
        **self_test(),
        "historical_metadata_verified": False,
        "actual_data_score_parity_test_passed": None,
        "processed_valid_times": len(times),
        "active_time_leads": int(table.groupby(keys[:2]).ngroups),
        "full_run": None,
        "scope": "CRPS and two twCRPS thresholds; not Brier or potential CRPS",
        "mask": "original all-model time/lead availability; model-specific station support",
        "exact_publication_reproduction_verified": False,
        "recovery_note": "Recovered from saved score rows; original in-memory parity and completion flags were not persisted."
    }
    summary["resumed_from_saved_scores"] = True
    summary["saved_score_rows"] = len(table)
    summary_path.write_text(json.dumps(summary, indent=2))
    plot_baseline(scores, comparisons, output)
    return scores, comparisons, summary


def plot_baseline(scores, comparisons, output):
    import matplotlib.pyplot as plt
    output = Path(output)
    labels = {"graph1": "GraphCast-GFS 1x1", "graph3": "GraphCast-GFS 3x3",
              "hrrr1": "HRRR 1x1", "hrrr9": "HRRR 7x9", "hrrr27": "HRRR 21x27"}
    for metric in METRICS:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for key, label in labels.items():
            d = scores[(scores.metric == metric) & (scores.model == key)]
            axes[0, 0].plot(d.lead_hours, d.mean_score, marker="o", label=label)
        axes[0, 0].set_title("Mean " + metric)
        axes[0, 0].legend(fontsize=8)
        for ax, (g, h) in zip(axes.flat[1:], PAIRS):
            d = comparisons[(comparisons.metric == metric) & (comparisons.comparison == f"{g}_minus_{h}")]
            ax.plot(d.lead_hours, d["mean"], marker="o")
            ax.fill_between(d.lead_hours, d.ci_lower, d.ci_upper, alpha=0.2)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"{labels[g]} minus {labels[h]}", fontsize=10)
        for ax in axes.flat:
            ax.set_xlabel("Lead time (h)")
            ax.set_xticks(HOURS)
        fig.savefig(output / f"baseline_{metric}.png", dpi=180)
        plt.close(fig)
