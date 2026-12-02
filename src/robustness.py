"""Stage 06: fixed forecast verification across observation policies.
Original score/weight estimand retained. Each forecast is read once per time;
scores are shared across policies where the observation is identical.
"""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import xarray as xr
from threadpoolctl import threadpool_limits
from . import baseline as b
from .raw_observations import hash_file, atomic_json, ATOL_MM
from .preprocessing_scenarios import SCENARIOS

VERSION = "robustness-v2-native-density"
LABELS = ("B0", *SCENARIOS)
KEYS = ["scenario", "valid_time", "lead_hours", "metric", "model"]
COLS = KEYS + ["weighted_sum", "weight_sum", "valid_pairs"]
BLOCK_DAYS = (7, 14)


def scores_by_policy(x, obs, qs):
    """C240 is the most permissive reconstructed policy. B0 may differ.
    Score the union once, then replace only genuinely different B0 values.
    Every other policy is a mask of C240, verified by the input gate.
    """
    i0, iu = LABELS.index("B0"), LABELS.index("C240")
    y = np.where(np.isfinite(obs[iu]), obs[iu], obs[i0])
    shared = b.score_matrix(x, y, qs)
    out = np.broadcast_to(shared, (len(LABELS), *shared.shape)).copy()
    diff = np.isfinite(obs[i0]) & (obs[i0] != y)
    if diff.any():
        out[i0][:, diff] = b.score_matrix(x[diff], obs[i0,diff], [q[diff] for q in qs])
    return np.where(np.isfinite(obs[:,None,:]), out, np.nan)


def batch_weights(kernel, valid):
    """Equivalent inverse-density weights for multiple support masks."""
    unique, inv = np.unique(valid, axis=0, return_inverse=True)
    # Preserve the stage-03 dtype and reduction order.
    w = np.stack([b.density_weights(kernel, mask) for mask in unique])
    return w[inv]


def self_test():
    tests = b.self_test()
    rng = np.random.default_rng(42)
    x = rng.random((8,9))*10
    y = rng.random(8)*10
    obs = np.tile(y,(len(LABELS),1))
    obs[0,0] += 2
    obs[0,1] = np.nan
    obs[1,2] = np.nan
    obs[2,3] = np.nan
    obs[3,4] = np.nan
    obs[4,3:5] = np.nan
    obs[6,5] = np.nan
    obs[7,6] = np.nan
    obs[8,7] = np.nan
    qs = [np.full(8,3.), np.full(8,7.)]
    shared = scores_by_policy(x,obs,qs)
    for i in range(len(LABELS)):
        np.testing.assert_allclose(shared[i],b.score_matrix(x,obs[i],qs),
                                   atol=1e-10,rtol=1e-10,equal_nan=True)
    kernel=b.density_kernel(np.arange(8.)+30,np.full(8,-90.))
    valid=np.isfinite(obs)
    valid[0]=False
    expected=np.stack([b.density_weights(kernel,v) for v in valid])
    np.testing.assert_allclose(batch_weights(kernel,valid),expected,atol=1e-12)
    lat32=np.linspace(30.,31.,8,dtype=np.float32)
    lon32=np.linspace(-90.,-89.,8,dtype=np.float32)
    kernel32=b.density_kernel(lat32,lon32)
    np.testing.assert_array_equal(batch_weights(kernel32,valid),
                                  np.stack([b.density_weights(kernel32,v) for v in valid]))
    tests.update({"policy_score_reuse_test":True,"batch_density_parity_test":True,
                  "native_float32_density_parity_test":True})
    return tests


def input_data(data_root, archive_root, scenario_root, baseline_root):
    scenario_root, baseline_root = Path(scenario_root), Path(baseline_root)
    manifest=json.loads((scenario_root/"scenario_manifest.json").read_text())
    p=scenario_root/"scenario_observations.nc"
    if hash_file(p)!=manifest["output_sha256"]:
        raise ValueError("Stage 05 scenario file checksum mismatch")
    if not all(manifest[k] for k in ("synthetic_tests_passed","B1_matches_stage04",
            "common_values_unchanged_across_policies","completeness_masks_nested")):
        raise ValueError("Stage 05 validation failed")
    with xr.open_dataset(p) as ds:
        obs=ds.precip.rename({"valid(UTC)":"time"}).transpose("scenario","station","time").load()
    if set(obs.scenario.values)!=set(LABELS) or obs.sizes["station"]!=873 or obs.sizes["time"]!=3901:
        raise ValueError("Unexpected full scenario axes")
    if any(obs.indexes[d].has_duplicates for d in obs.dims):
        raise ValueError("Duplicate scenario coordinates")
    obs=obs.sel(scenario=list(LABELS))
    reference=Path(data_root)/"extracted"/"obs"/"obs.nc"
    with xr.open_dataset(reference) as ds:
        ref=ds.precip.rename({"valid(UTC)":"time"}).transpose("station","time")
        ref=ref.assign_coords(station=b.ids(ref).to_numpy()).sel(station=obs.station,time=obs.time).load()
    np.testing.assert_allclose(obs.sel(scenario="B0").values,ref.values,atol=0,rtol=0,equal_nan=True)
    union=obs.sel(scenario="C240").values
    for k in SCENARIOS:
        v=obs.sel(scenario=k).values
        m=np.isfinite(v)
        if np.any(m & ~np.isfinite(union)) or not np.array_equal(v[m],union[m]):
            raise ValueError(f"Policy {k} is not an exact mask of C240")
    meta_path=baseline_root/"baseline_station_metadata.csv"
    meta=pd.read_csv(meta_path,dtype={"station":str}).set_index("station")
    if meta.index.has_duplicates:
        raise ValueError("Duplicate stage 03 station metadata")
    original=pd.read_csv(baseline_root/"baseline_time_lead.csv",parse_dates=["valid_time"])
    if original.duplicated(KEYS[1:]).any():
        raise ValueError("Duplicate stage 03 baseline rows")
    return obs,meta,original,manifest


def forecast_paths(root):
    hs, graphs, sets = {},{},[]
    for k,(folder,var,_) in b.MODELS.items():
        paths=sorted((root/folder).glob("*.nc"))
        if not paths:
            raise FileNotFoundError(folder)
        with xr.open_dataset(paths[0],decode_timedelta=True) as ds:
            sets.append(set(b.ids(ds[var])))
        if k.startswith("graph"):
            if len(paths)!=1:
                raise ValueError(f"Unexpected GraphCast file count: {k}")
            graphs[k]=paths[0]
        else:
            mapping={}
            for p in paths:
                match=re.fullmatch(r"hrrr_(\d{8})_(\d{2})_00\.nc",p.name)
                if not match:
                    raise ValueError(p.name)
                t=pd.to_datetime("".join(match.groups()),format="%Y%m%d%H")
                if t in mapping:
                    raise ValueError(f"Duplicate time {k}: {t}")
                mapping[t]=p
            hs[k]=mapping
    return graphs,hs,set.union(*sets)


def frozen_thresholds(meta,archive_root,stations):
    """Reuse exactly Notebook 03 threshold mapping and density coordinates."""
    meta=meta.loc[stations]
    qs,ks=[],[]
    for label in ("0.99","0.999"):
        q=meta[f"threshold_{label}"].to_numpy(float)
        lat=meta[f"grid_latitude_{label}"].to_numpy(float)
        lon=meta[f"grid_longitude_{label}"].to_numpy(float)
        if not np.isfinite(np.stack([q,lat,lon])).all():
            raise ValueError("Missing stage 03 scoring metadata")
        with xr.open_dataarray(Path(archive_root)/f"clim_{label}.nc") as g:
            point=g.sel(latitude=xr.DataArray(lat,dims="station"),
                        longitude=xr.DataArray(lon,dims="station")).load()
        np.testing.assert_allclose(q,point.values,atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(lat,point.latitude.values,atol=1e-10,rtol=0)
        np.testing.assert_allclose(lon,point.longitude.values,atol=1e-10,rtol=0)
        qs.append(point.values.astype(float))
        # Native grid coordinate dtype is required for stage-03 parity.
        ks.append(b.density_kernel(point.latitude.values,point.longitude.values))
    return qs,ks


def read_chunk(path,record_path,signature):
    if not path.exists() or not record_path.exists():
        return None
    r=json.loads(record_path.read_text())
    if r["signature"]!=signature or hash_file(path)!=r["sha256"]:
        raise ValueError(f"Checkpoint provenance mismatch: {path}")
    d=pd.read_csv(path,parse_dates=["valid_time"])
    if len(d)!=r["rows"] or d.duplicated(KEYS).any():
        raise ValueError(f"Corrupt checkpoint: {path}")
    return d


def score_chunk(times,obs,graphs,hs,stations,qs,kernels):
    rows=[]
    parity=set()
    for t in times:
        y=obs.sel(time=t).values.astype(float)
        arrays={k:b._read_model(ds.sel(time=t),k,stations) for k,ds in graphs.items()}
        for k,mapping in hs.items():
            with xr.open_dataset(mapping[t],decode_timedelta=True) as ds:
                arrays[k]=b._read_model(ds,k,stations)
        available=np.logical_and.reduce([np.isfinite(a).any(axis=(0,2)) for a in arrays.values()])
        for j in np.flatnonzero(available):
            scored={k:scores_by_policy(a[:,j,:],y,qs) for k,a in arrays.items()}
            for k,a in arrays.items():
                if k in parity:
                    continue
                x=a[:,j,:]
                sample=np.flatnonzero(np.isfinite(x).all(axis=1)&np.isfinite(y[0]))[:3]
                if len(sample):
                    for m,q in enumerate((None,*qs)):
                        expected=b.official(x[sample],y[0,sample],None if q is None else q[sample])
                        np.testing.assert_allclose(scored[k][0,m,sample],expected,atol=1e-7,rtol=1e-7)
                    parity.add(k)
            w99=batch_weights(kernels[0],np.isfinite(scored["hrrr27"][:,1]))
            w999=batch_weights(kernels[1],np.isfinite(scored["hrrr27"][:,2]))
            for m,metric in enumerate(b.METRICS):
                w=w999 if m==2 else w99
                for k,s in scored.items():
                    v=s[:,m,:]
                    valid=np.isfinite(v)
                    num=np.sum(np.where(valid,v,0)*w,axis=1)
                    den=np.sum(np.where(valid,w,0),axis=1)
                    n=valid.sum(axis=1)
                    rows.extend((label,t,int(b.HOURS[j]),metric,k,float(num[i]),float(den[i]),int(n[i]))
                                for i,label in enumerate(LABELS))
    return pd.DataFrame(rows,columns=COLS),sorted(parity)


def baseline_gate(table,original,times,full):
    a=table[table.scenario=="B0"].drop(columns="scenario")
    old=original[original.valid_time.isin(times)]
    cols=["weighted_sum","weight_sum","valid_pairs"]
    z=a.merge(old[KEYS[1:]+cols],on=KEYS[1:],how="outer",suffixes=("_new","_old"),indicator=True,validate="one_to_one")
    if not (z._merge=="both").all() or not len(z):
        raise ValueError("B0 score row keys differ from stage 03")
    errors={}
    for col in cols:
        new,old=z[col+"_new"].to_numpy(),z[col+"_old"].to_numpy()
        errors[col]=float(np.max(np.abs(new-old)))
        np.testing.assert_allclose(new,old,atol=1e-6 if col!="valid_pairs" else 0,
                                   rtol=1e-8 if col!="valid_pairs" else 0, err_msg=f"B0 component: {col}")
    if full and len(z)!=len(original):
        raise ValueError("Full stage 03 score coverage differs")
    return {"B0_stage03_parity_passed":True,"B0_rows_compared":len(z),
            "B0_max_absolute_component_error":errors}


def significance(lo,hi):
    if not np.isfinite([lo,hi]).all():
        return "unavailable"
    return "GraphCast better" if hi<0 else "HRRR better" if lo>0 else "inconclusive"


def policy_effects(table):
    """Paired changes in daily-time model score differences vs B1.
    Fixed calendar block bootstrap (7 and 14 days), paired within time.
    Point estimate is equally weighted over jointly available valid times.
    Marginal 99% intervals, exploratory, no multiplicity correction.
    """
    rows=[]
    for (metric,lead),sub in table.groupby(["metric","lead_hours"],sort=True):
        pivot=sub.pivot(index="valid_time",columns=["scenario","model"],values="station_mean").sort_index()
        for g,h in b.PAIRS:
            control=pivot[("B1",g)]-pivot[("B1",h)]
            for k in LABELS:
                if k=="B1":
                    continue
                alt=pivot[(k,g)]-pivot[(k,h)]
                delta=(alt-control).dropna()
                for days in BLOCK_DAYS:
                    # Calendar bins anchored to study start, including missing periods.
                    start=pd.Timestamp("2022-01-01")
                    end=pd.Timestamp("2024-09-02")
                    nblocks=int((end-start).days//days)+1
                    ix=((delta.index-start).days//days).to_numpy()
                    sums=np.bincount(ix,weights=delta.values,minlength=nblocks)
                    counts=np.bincount(ix,minlength=nblocks)
                    occupied=int((counts>0).sum())
                    lo=hi=np.nan
                    if occupied>=10:
                        rng=np.random.default_rng(20261202)
                        draw=rng.integers(0,nblocks,size=(2000,nblocks))
                        den=counts[draw].sum(axis=1)
                        boot=np.divide(sums[draw].sum(axis=1),den,out=np.full(2000,np.nan),where=den>0)
                        lo,hi=np.nanquantile(boot,[.005,.995])
                    rows.append({"scenario":k,"metric":metric,"comparison":f"{g}_minus_{h}",
                                 "lead_hours":int(lead),"block_days":days,"paired_times":len(delta),
                                 "occupied_blocks":occupied,"mean_delta_vs_B1":float(delta.mean()),
                                 "ci_lower":lo,"ci_upper":hi})
    return pd.DataFrame(rows)


def summarize(table,times,output,full):
    table["station_mean"]=table.weighted_sum/table.weight_sum.replace(0,np.nan)
    table.to_csv(output/"robustness_time_lead.csv.gz",index=False,compression="gzip")
    scores=table.groupby(["scenario","metric","model","lead_hours"],as_index=False)[
        ["weighted_sum","weight_sum","valid_pairs"]].sum()
    scores["mean_score"]=scores.weighted_sum/scores.weight_sum.replace(0,np.nan)
    keys=["metric","model","lead_hours"]
    base=scores[scores.scenario=="B1"][keys+["mean_score","valid_pairs"]].rename(
        columns={"mean_score":"B1_mean_score","valid_pairs":"B1_valid_pairs"})
    scores=scores.merge(base,on=keys,validate="many_to_one")
    scores["delta_vs_B1"]=scores.mean_score-scores.B1_mean_score
    scores["pct_delta_vs_B1"]=100*scores.delta_vs_B1/scores.B1_mean_score.replace(0,np.nan)
    scores.to_csv(output/"robustness_scores.csv",index=False)
    if not full:
        return scores,pd.DataFrame(),pd.DataFrame()
    comps=[]
    for k in LABELS:
        d=b.calculate_comparisons(table[table.scenario==k],times)
        d.insert(0,"scenario",k)
        comps.append(d)
    comparisons=pd.concat(comps,ignore_index=True)
    comparisons["conclusion"]=[significance(lo,hi) for lo,hi in zip(comparisons.ci_lower,comparisons.ci_upper)]
    keys=["metric","comparison","lead_hours"]
    base=comparisons[comparisons.scenario=="B1"][keys+["mean","conclusion"]].rename(
        columns={"mean":"B1_mean","conclusion":"B1_conclusion"})
    comparisons=comparisons.merge(base,on=keys,validate="many_to_one")
    comparisons["delta_vs_B1"]=comparisons["mean"]-comparisons.B1_mean
    comparisons["conclusion_changed"]=comparisons.conclusion!=comparisons.B1_conclusion
    comparisons["mean_ranking_reversed"]=(comparisons["mean"]*comparisons.B1_mean)<0
    comparisons.to_csv(output/"robustness_diebold_mariano.csv",index=False)
    effects=policy_effects(table)
    effects.to_csv(output/"paired_policy_effects.csv",index=False)
    return scores,comparisons,effects


def run_robustness(data_root,archive_root,scenario_root,baseline_root,output,max_times=None,batch_size=50):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    checks=self_test()
    obs,meta,original,manifest=input_data(data_root,archive_root,scenario_root,baseline_root)
    root=Path(data_root)/"extracted"
    paths,hs,union=forecast_paths(root)
    stations=sorted(union.intersection(b.ids(obs)))
    obs=obs.sel(station=stations)
    qs,kernels=frozen_thresholds(meta,archive_root,stations)
    full=max_times is None
    with ExitStack() as stack, threadpool_limits(limits=1):
        graphs={k:stack.enter_context(xr.open_dataset(p,decode_timedelta=True)) for k,p in paths.items()}
        times=sorted(set(pd.DatetimeIndex(obs.time.values)).intersection(
            *[set(pd.DatetimeIndex(ds.time.values)) for ds in graphs.values()],*[set(m) for m in hs.values()]))
        if max_times is not None:
            times=times[:max_times]
        if not times or batch_size<1:
            raise ValueError("Invalid run time selection")
        config={"version":VERSION,"scenario_sha256":manifest["output_sha256"],
                "baseline_metadata_sha256":hash_file(Path(baseline_root)/"baseline_station_metadata.csv"),
                "baseline_table_sha256":hash_file(Path(baseline_root)/"baseline_time_lead.csv"),
                "code_sha256":{p.name:hash_file(p) for p in (Path(__file__),Path(b.__file__))},
                "archives":{k:(root/v[0]/".verified_archive").read_text() for k,v in b.MODELS.items()},
                "times_sha256":hashlib.sha256(pd.DatetimeIndex(times).asi8.tobytes()).hexdigest(),
                "batch_size":batch_size,"full":full,"numpy":np.__version__,"pandas":pd.__version__,
                "xarray":xr.__version__}
        signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        checkpoint=output/"checkpoints"/signature
        checkpoint.mkdir(parents=True,exist_ok=True)
        chunks=[]
        parity=set()
        for start in range(0,len(times),batch_size):
            tt=times[start:start+batch_size]
            path=checkpoint/f"{start:06d}.csv.gz"
            record=checkpoint/f"{start:06d}.json"
            d=read_chunk(path,record,signature)
            if d is None:
                d,passed=score_chunk(tt,obs,graphs,hs,stations,qs,kernels)
                # Validate each batch against the original baseline before checkpointing.
                if len(d):
                    baseline_gate(d,original,tt,False)
                elif original.valid_time.isin(tt).any():
                    raise ValueError("Missing baseline time-lead rows")
                part=path.with_suffix(".part")
                d.to_csv(part,index=False,compression="gzip")
                part.replace(path)
                atomic_json(record,{"signature":signature,"sha256":hash_file(path),"rows":len(d),"parity":passed})
            else:
                passed=json.loads(record.read_text())["parity"]
            parity.update(passed)
            chunks.append(d)
            print(f"{min(start+batch_size,len(times))}/{len(times)} valid times; checkpoint saved",flush=True)
    table=pd.concat(chunks,ignore_index=True)
    if table.duplicated(KEYS).any() or not (table.groupby(KEYS[1:3]).size()==len(LABELS)*len(b.METRICS)*len(b.MODELS)).all():
        raise ValueError("Incomplete or duplicate scenario score groups")
    gate=baseline_gate(table,original,times,full)
    if set(b.MODELS)!=parity:
        raise ValueError(f"Actual-score parity incomplete: {sorted(parity)}")
    scores,comparisons,effects=summarize(table,times,output,full)
    report={**checks,**gate,"full_run":full,"processed_valid_times":len(times),
            "active_time_leads":int(table.groupby(KEYS[1:3]).ngroups),
            "model_station_union":len(stations),"scenario_count":len(LABELS),
            "score_rows":len(table),"actual_parity_models":sorted(parity),
            "checkpoint_signature":signature,"configuration":config,
            "historical_metadata_verified":False,"exact_publication_reproduction_verified":False,
            "climatology_units_verified":not manifest["climatology"]["units_require_independent_verification"],
            "score_thresholds":"frozen stage 03 archived numerical values",
            "density_kernel_dtypes":[str(k.dtype) for k in kernels],
            "density_implementation":"native coordinate dtype and original stage 03 reduction; deduplicated masks",
            "mask":"original all-model time/lead availability; model-specific station support; scenario-specific density weights",
            "policy_effects":"paired time differences; fixed 7/14-day calendar block bootstrap, marginal 99% intervals; exploratory",
            "common_support_note":"All reconstructed policies preserve exact values on shared observation cells. With identical sample and weights their scores coincide by construction; observed changes reflect sample selection and weight redistribution.",
            "B0_B1_note":"Separate source vintage comparison; not a preprocessing treatment.",
            "scope":"CRPS and two twCRPS thresholds; no Brier or potential CRPS"}
    atomic_json(output/"robustness_summary.json",report)
    return scores,comparisons,effects,report
