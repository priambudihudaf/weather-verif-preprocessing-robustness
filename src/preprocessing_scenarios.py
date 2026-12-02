"""Stage 05: controlled observation preprocessing from immutable stage-04 sufficient statistics.

The additional QC rules are exploratory six-hour screening policies inspired
by RainGaugeQC, not implementations of that algorithm or validated error labels.
No forecasts are used to choose thresholds or screen observations.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xarray as xr
from .raw_observations import load_reference, hash_file, atomic_json, VERSION, ATOL_MM

SCENARIOS = ("B1", "Q1", "Q2", "Q3", "C240", "C270", "C330", "C360")
PARAMETERS = {"range_multiplier": 3.0, "range_floor_mm": 50.0,
              "spatial_radius_km": 100.0, "spatial_max_neighbors": 8,
              "spatial_min_valid_neighbors": 3, "spatial_min_target_mm": 50.0,
              "spatial_min_excess_mm": 30.0, "spatial_ratio": 5.0,
              "spatial_median_floor_mm": 1.0}
CLIM_MD5 = {"0.99": "7acc20cd25b2266c5bc54f43af5a92a2",
            "0.999": "0e282e11e09509bf3f85d89e8083ec34"}


def completeness(sums, counts, minimum):
    return np.where((counts >= minimum) & np.isfinite(sums) & (sums < 840.), sums, np.nan)


def distance_km(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    a = (np.sin((lat[:, None] - lat[None, :])/2)**2
         + np.cos(lat[:, None])*np.cos(lat[None, :])
         * np.sin((lon[:, None] - lon[None, :])/2)**2)
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def spatial_flags(base, lat, lon, p):
    """One pass over unfiltered B1 neighbors. Never use the target itself.

    Missing neighbors are ignored; insufficient support is not a QC failure.
    The rule detects high-side local disagreement, not established gauge error.
    """
    import warnings
    d = distance_km(lat, lon)
    np.fill_diagonal(d, np.inf)
    flags = np.zeros(base.shape, dtype=bool)
    support = np.zeros(base.shape, dtype=np.int16)
    for i in range(len(lat)):
        near = np.flatnonzero(d[i] <= p["spatial_radius_km"])
        near = near[np.argsort(d[i, near], kind="stable")][:p["spatial_max_neighbors"]]
        if not len(near):
            continue
        v = base[near]
        n = np.isfinite(v).sum(axis=0)
        support[i] = n
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            med = np.nanmedian(v, axis=0)
        x = base[i]
        flags[i] = ((n >= p["spatial_min_valid_neighbors"]) & np.isfinite(x)
                    & (x >= p["spatial_min_target_mm"])
                    & (x-med >= p["spatial_min_excess_mm"])
                    & (x >= p["spatial_ratio"]*np.maximum(med, p["spatial_median_floor_mm"])))
    return flags, support


def climatology(archive_root, metadata, stations, unit="auto"):
    """Select fixed historical ERA5 thresholds; report explicit unit decision.

    Some archived grids lack units. Use a documented disjoint magnitude check
    only if units are absent. Fail for ambiguous scales or inconsistent grids.
    These QC/event diagnostics use mm; no baseline scoring threshold is changed.
    """
    vals, native, attrs, grid_coords = [], [], [], []
    lat = xr.DataArray(metadata.latitude.to_numpy(float), dims="station", coords={"station": stations})
    lon = xr.DataArray(metadata.longitude.to_numpy(float)%360, dims="station", coords={"station": stations})
    for q in ("0.99", "0.999"):
        path = Path(archive_root)/f"clim_{q}.nc"
        if hash_file(path, "md5") != CLIM_MD5[q]:
            raise ValueError(f"Climatology checksum mismatch: {path}")
        with xr.open_dataarray(path) as g:
            point = g.sel(latitude=lat, longitude=lon, method="nearest").load()
            native.append(point.values.astype(float))
            attrs.append(str(g.attrs.get("units", "")).strip().lower())
            grid_coords.append((point.latitude.values, point.longitude.values))
    if not all(np.isfinite(a).all() and (a >= 0).all() for a in native):
        raise ValueError("Invalid climatological quantiles")
    if np.any(native[1] < native[0]):
        raise ValueError("Nonmonotone quantiles")
    if not all(np.array_equal(a,b) for a,b in zip(*grid_coords)):
        raise ValueError("Climatology grids differ")
    known = {"m":"m", "metre":"m", "meter":"m", "meters":"m", "metres":"m",
             "mm":"mm", "millimeter":"mm", "millimetre":"mm", "kg m-2":"mm", "kg/m2":"mm",
             "kg m**-2":"mm", "kg m^-2":"mm"}
    labels = {known[a] for a in attrs if a in known}
    if len(labels) > 1 or any(a and a not in known for a in attrs):
        raise ValueError(f"Unrecognized or conflicting unit attributes: {attrs}")
    med = float(np.median(native[1]))
    if unit == "auto":
        if labels:
            unit = labels.pop()
            reason = "declared NetCDF units"
        elif 0.001 <= med <= 0.2:
            unit, reason = "m", "missing attribute; disjoint median magnitude heuristic"
        elif 1 <= med <= 200:
            unit, reason = "mm", "missing attribute; disjoint median magnitude heuristic"
        else:
            raise ValueError(f"Ambiguous native q999 median {med}; inspect source units")
    else:
        if unit not in ("m","mm") or (labels and unit not in labels):
            raise ValueError("Explicit unit conflicts with recognized metadata")
        reason = "explicit user configuration"
    vals = [a * (1000 if unit == "m" else 1) for a in native]
    if not 1 <= float(np.median(vals[1])) <= 200:
        raise ValueError("Implausible median q999 in mm; inspect units")
    report = {"native_units": unit, "unit_decision": reason, "netcdf_unit_attributes": attrs,
              "native_q999_median": med, "q999_median_mm": float(np.median(vals[1])),
              "units_require_independent_verification": not any(attrs)}
    meta = metadata.copy()
    for i, q in enumerate(("099", "0999")):
        meta[f"q{q}_native"] = native[i]
        meta[f"q{q}_mm"] = vals[i]
    meta["grid_latitude"], meta["grid_longitude"] = grid_coords[0]
    return vals, meta, report


def self_test():
    sums = np.array([1., 2., 3., 4., 5., 840., np.nan])
    count = np.array([239, 240, 299, 300, 360, 360, 360])
    np.testing.assert_allclose(completeness(sums, count, 300),
                               [np.nan,np.nan,np.nan,4,5,np.nan,np.nan], equal_nan=True)
    np.testing.assert_allclose(completeness(sums, count, 240),
                               [np.nan,2,3,4,5,np.nan,np.nan], equal_nan=True)
    x = np.array([[70.,70.],[0.,np.nan],[2.,np.nan],[3.,4.]])
    flags, n = spatial_flags(x,np.array([35.,35.1,35.2,35.3]),np.full(4,-90.),PARAMETERS)
    assert flags[0].tolist() == [True,False] and n[0].tolist() == [3,1]
    assert not flags[1:].any()
    return True


def run_scenarios(reconstruction_root, archive_root, output, local_root, climate_unit="auto"):
    output, recon = Path(output), Path(reconstruction_root)
    output.mkdir(parents=True,exist_ok=True)
    assert self_test()
    report4 = json.loads((recon/"reconstruction_summary.json").read_text())
    if (report4["mode"]!="full" or not report4["full_station_coverage"]
        or report4["failed_stations"] or report4["reconstruction_version"]!=VERSION
        or report4["duplicate_minute_rows"]):
        raise ValueError("Full, version-matched, duplicate-free stage 04 required")
    original = load_reference(archive_root, local_root)
    stations = original.station.values.astype(str)
    times = original["valid(UTC)"].values
    path = recon/"reconstructed_obs.nc"
    with xr.open_dataset(path) as ds:
        if ds.attrs.get("reconstruction_version")!=VERSION:
            raise ValueError("Unexpected reconstruction version")
        if set(ds.station.values.astype(str)) != set(stations) or not np.array_equal(ds["valid(UTC)"].values,times):
            raise ValueError("Station/time coordinates differ from original")
        data = ds.sel(station=stations).load()
    audit = pd.read_csv(recon/"station_reconstruction_audit.csv",dtype={"station":str}).set_index("station").loc[stations]
    if len(audit)!=len(stations) or audit.index.has_duplicates or not (audit.status=="ok").all():
        raise ValueError("Invalid reconstruction audit")
    if audit.off_minute_rows.sum()!=0:
        raise ValueError("Off-minute rows require explicit completeness policy")
    metadata = pd.read_csv(recon/"source_station_metadata.csv",dtype={"station":str}).set_index("station").loc[stations]
    if metadata.index.has_duplicates or not np.isfinite(metadata[["latitude","longitude"]].to_numpy(float)).all():
        raise ValueError("Invalid source station coordinates")
    sums = data.sum_before_6h_limit_mm.transpose("station","valid(UTC)").values
    counts = data.valid_rows_after_qc.transpose("station","valid(UTC)").values
    if (counts<0).any() or (counts>360).any():
        raise ValueError("Invalid minute completeness counts")
    base = completeness(sums,counts,300)
    stored = data.precip.transpose("station","valid(UTC)").values
    np.testing.assert_allclose(base,stored,atol=ATOL_MM,rtol=0,equal_nan=True)
    b0 = original.values
    if int((~np.isclose(b0,base,atol=ATOL_MM,rtol=0,equal_nan=True)).sum()) != report4["all_cell_mismatch"]:
        raise ValueError("B0/B1 differences no longer match stage 04 audit")
    qs, meta, unit_report = climatology(archive_root,metadata,stations,climate_unit)
    p = PARAMETERS.copy()
    range_limit = np.maximum(p["range_floor_mm"],p["range_multiplier"]*qs[1])
    range_flag = np.isfinite(base) & (base>range_limit[:,None])
    spatial_flag,support = spatial_flags(base,meta.latitude.to_numpy(float),meta.longitude.to_numpy(float),p)
    scenarios = {"B1":base,"Q1":np.where(range_flag,np.nan,base),
                 "Q2":np.where(spatial_flag,np.nan,base),
                 "Q3":np.where(range_flag|spatial_flag,np.nan,base)}
    for m in (240,270,330,360):
        scenarios[f"C{m}"] = completeness(sums,counts,m)
    for lo, hi in zip(["C240","C270","B1","C330"],["C270","B1","C330","C360"]):
        assert not (np.isfinite(scenarios[hi]) & ~np.isfinite(scenarios[lo])).any()
    for k in ("Q1","Q2","Q3"):
        assert not (np.isfinite(scenarios[k]) & ~np.isfinite(base)).any()
    for k,v in scenarios.items():
        common = np.isfinite(base)&np.isfinite(v)
        np.testing.assert_array_equal(v[common],base[common])
    meta["range_limit_mm"]=range_limit
    meta.to_csv(output/"scenario_station_metadata.csv")
    labels = ["B0",*SCENARIOS]
    all_values = {"B0":b0,**scenarios}
    rows,station_rows,monthly_rows = [],[],[]
    month = pd.DatetimeIndex(times).to_period("M").astype(str).to_numpy()
    for k in labels:
        v=all_values[k]
        valid=np.isfinite(v)
        bv=np.isfinite(base)
        added=valid&~bv
        removed=bv&~valid
        common=valid&bv
        changed=common&~np.isclose(v,base,atol=ATOL_MM,rtol=0)
        e99=valid&(v>qs[0][:,None])
        e999=valid&(v>qs[1][:,None])
        base_e999=bv&(base>qs[1][:,None])
        rows.append({"scenario":k,"valid_cells":int(valid.sum()),"valid_fraction":float(valid.mean()),
                     "added_vs_B1":int(added.sum()),"removed_vs_B1":int(removed.sum()),
                     "common_with_B1":int(common.sum()),"changed_common_values":int(changed.sum()),
                     "extreme_099":int(e99.sum()),"extreme_0999":int(e999.sum()),
                     "B1_extreme_0999_removed":int((removed&base_e999).sum()),
                     "mean_valid_mm":float(np.nanmean(v))})
        for i,s in enumerate(stations):
            station_rows.append({"scenario":k,"station":s,"valid_cells":int(valid[i].sum()),
                                 "added_vs_B1":int(added[i].sum()),"removed_vs_B1":int(removed[i].sum()),
                                 "extreme_099":int(e99[i].sum()),"extreme_0999":int(e999[i].sum())})
        for m in np.unique(month):
            ix=month==m
            monthly_rows.append({"scenario":k,"month":m,"valid_cells":int(valid[:,ix].sum()),
                                 "added_vs_B1":int(added[:,ix].sum()),"removed_vs_B1":int(removed[:,ix].sum()),
                                 "extreme_099":int(e99[:,ix].sum()),"extreme_0999":int(e999[:,ix].sum())})
    summary=pd.DataFrame(rows)
    summary.to_csv(output/"scenario_summary.csv",index=False)
    pd.DataFrame(station_rows).to_csv(output/"scenario_by_station.csv",index=False)
    pd.DataFrame(monthly_rows).to_csv(output/"scenario_by_month.csv",index=False)
    flags=[]
    for i,j in zip(*np.where(range_flag|spatial_flag)):
        flags.append({"station":stations[i],"valid_time":str(times[j]),"B1_mm":float(base[i,j]),
                      "range_flag":bool(range_flag[i,j]),"spatial_flag":bool(spatial_flag[i,j]),
                      "range_limit_mm":float(range_limit[i]),"valid_neighbors":int(support[i,j])})
    pd.DataFrame(flags,columns=["station","valid_time","B1_mm","range_flag","spatial_flag",
                                "range_limit_mm","valid_neighbors"]).to_csv(output/"qc_flagged_cases.csv",index=False)
    dims=("scenario","station","valid(UTC)")
    ds=xr.Dataset({"precip":(dims,np.stack([all_values[k] for k in labels])),
                   "range_flag":(("station","valid(UTC)"),range_flag.astype("int8")),
                   "spatial_flag":(("station","valid(UTC)"),spatial_flag.astype("int8")),
                   "spatial_valid_neighbors":(("station","valid(UTC)"),support),
                   "clim_099_mm":("station",qs[0]),"clim_0999_mm":("station",qs[1])},
                  coords={"scenario":labels,"station":stations,"valid(UTC)":times})
    ds.precip.attrs["units"]="mm"
    ds.attrs["note"]="B0 is published archive; B1 and eight-policy family use the same reconstructed source. QC flags are sensitivity screens."
    tmp=output/"scenario_observations.part.nc"
    ds.to_netcdf(tmp,engine="netcdf4",encoding={"precip":{"zlib":True,"complevel":4,"chunksizes":(1,min(100,len(stations)),min(500,len(times)))}})
    tmp.replace(output/"scenario_observations.nc")
    manifest={"synthetic_tests_passed":True,"station_count":len(stations),"time_count":len(times),
              "policy_count":len(SCENARIOS),"published_reference_count":1,"scenario_ids":labels,
              "B1_matches_stage04":True,"B0_B1_mismatched_cells":report4["all_cell_mismatch"],
              "common_values_unchanged_across_policies":True,"completeness_masks_nested":True,
              "raw_minutes_read":0,"new_raw_downloads":0,"range_flagged":int(range_flag.sum()),
              "spatial_flagged":int(spatial_flag.sum()),"both_flags":int((range_flag&spatial_flag).sum()),
              "B1_valid_without_spatial_support":int((np.isfinite(base)&(support<p["spatial_min_valid_neighbors"])).sum()),
              "parameters":p,"climatology":unit_report,"reconstruction_sha256":hash_file(path),
              "output_sha256":hash_file(output/"scenario_observations.nc"),
              "historical_metadata_verified":False,"forecast_verification_performed":False,
              "method_note":"Exploratory high-side six-hour screening; no radar or independent gauge truth. Thresholds chosen before forecast scoring, not validated QC cutoffs. No imputation or artificial perturbation."}
    atomic_json(output/"scenario_manifest.json",manifest)
    return summary,manifest
