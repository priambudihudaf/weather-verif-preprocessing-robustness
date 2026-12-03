"""Stage 07: post-run audit, joint block-bootstrap inference and figures.
No forecast rescoring. Post-hoc analysis, not preregistered confirmation.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .raw_observations import hash_file, atomic_json

METRICS=("crps","twcrps_099","twcrps_0999")
MODELS=("graph1","graph3","hrrr1","hrrr9","hrrr27")
PAIRS=(("graph1","hrrr1"),("graph1","hrrr9"),("graph3","hrrr27"))
POLICIES=("B1","Q1","Q2","Q3","C240","C270","C330","C360")
LABELS=("B0",*POLICIES)
HOURS=tuple(range(6,49,6))
KEY=["scenario","metric","comparison","lead_hours"]
SKEY=["scenario","metric","model","lead_hours"]
TKEY=["scenario","valid_time","lead_hours","metric","model"]
START=pd.Timestamp("2022-01-01")
END=pd.Timestamp("2024-09-02")
VERSION="final-analysis-v1"
COLORS={"B0":"#888888","B1":"#242424","Q1":"#0072B2","Q2":"#56B4E9",
        "Q3":"#009E73","C240":"#CC79A7","C270":"#E69F00","C330":"#A6761D","C360":"#D55E00"}
METRIC_LABEL={"crps":"CRPS","twcrps_099":"twCRPS (99th percentile)","twcrps_0999":"twCRPS (99.9th percentile)"}
PAIR_LABEL={"graph1_minus_hrrr1":"GraphCast 1×1 vs HRRR 1×1",
            "graph1_minus_hrrr9":"GraphCast 1×1 vs HRRR 7×9",
            "graph3_minus_hrrr27":"GraphCast 3×3 vs HRRR 21×27"}


def require_grid(df,keys,levels):
    want=pd.MultiIndex.from_product(levels,names=keys)
    got=pd.MultiIndex.from_frame(df[keys])
    if got.has_duplicates or len(got)!=len(want) or len(want.difference(got)):
        raise ValueError(f"Incomplete or duplicate grid: {keys}")


def close(a,b,name,atol=1e-10,rtol=1e-9):
    np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=atol,rtol=rtol,equal_nan=True,err_msg=name)


def load_audit(project):
    project=Path(project)
    rob=project/"results"/"robustness"
    scen=project/"results"/"scenarios"
    rec=project/"results"/"reconstruction"
    base=project/"results"/"baseline"
    align=project/"results"/"alignment"
    files={"run":rob/"robustness_summary.json","scores":rob/"robustness_scores.csv",
           "dm":rob/"robustness_diebold_mariano.csv","effects":rob/"paired_policy_effects.csv",
           "time":rob/"robustness_time_lead.csv.gz","scenario":scen/"scenario_summary.csv",
           "manifest":scen/"scenario_manifest.json","reconstruction":rec/"reconstruction_summary.json",
           "baseline":base/"baseline_time_lead.csv","baseline_meta":base/"baseline_station_metadata.csv",
           "scenario_meta":scen/"scenario_station_metadata.csv","alignment":align/"common_valid_times.csv",
           "clim99":project/"cache"/"archives"/"clim_0.99.nc",
           "clim999":project/"cache"/"archives"/"clim_0.999.nc"}
    run=json.loads(files["run"].read_text())
    manifest=json.loads(files["manifest"].read_text())
    rec_report=json.loads(files["reconstruction"].read_text())
    if not run["full_run"] or not run["B0_stage03_parity_passed"] or run["processed_valid_times"]!=3892:
        raise ValueError("Validated full stage 06 required")
    if run["configuration"]["scenario_sha256"]!=manifest["output_sha256"]:
        raise ValueError("Scenario provenance mismatch")
    if hash_file(files["baseline"])!=run["configuration"]["baseline_table_sha256"] or hash_file(files["baseline_meta"])!=run["configuration"]["baseline_metadata_sha256"]:
        raise ValueError("Baseline provenance mismatch")
    if not manifest["common_values_unchanged_across_policies"] or not manifest["completeness_masks_nested"]:
        raise ValueError("Stage 05 invariants not satisfied")
    s=pd.read_csv(files["scores"]); d=pd.read_csv(files["dm"]); e=pd.read_csv(files["effects"])
    o=pd.read_csv(files["scenario"])
    t=pd.read_csv(files["time"],parse_dates=["valid_time"])
    times=pd.DatetimeIndex(pd.read_csv(files["alignment"],parse_dates=["valid_time"]).valid_time)
    pairs=[f"{g}_minus_{h}" for g,h in PAIRS]
    require_grid(s,SKEY,[LABELS,METRICS,MODELS,HOURS])
    require_grid(d,KEY,[LABELS,METRICS,pairs,HOURS])
    require_grid(e,KEY+["block_days"],[[k for k in LABELS if k!="B1"],METRICS,pairs,HOURS,[7,14]])
    if set(o.scenario)!=set(LABELS) or o.scenario.duplicated().any():
        raise ValueError("Observation summary scenario keys")
    if len(t)!=run["score_rows"] or t.duplicated(TKEY).any():
        raise ValueError("Time-level record count/keys")
    if set(t.scenario)!=set(LABELS) or set(t.metric)!=set(METRICS) or set(t.model)!=set(MODELS):
        raise ValueError("Unexpected time-level categories")
    if len(times)!=3892 or times.has_duplicates or not t.valid_time.isin(times).all():
        raise ValueError("Alignment coverage mismatch")
    groups=t.groupby(["valid_time","lead_hours"]).size()
    if len(groups)!=run["active_time_leads"] or not (groups==135).all():
        raise ValueError("Time-lead group coverage mismatch")
    close(t.station_mean,t.weighted_sum/t.weight_sum.replace(0,np.nan),"station means")
    agg=t.groupby(SKEY)[["weighted_sum","weight_sum","valid_pairs"]].sum()
    sr=s.set_index(SKEY).sort_index()
    for col in agg:
        close(agg[col].reindex(sr.index),sr[col],col,atol=1e-6)
    close(sr.mean_score,sr.weighted_sum/sr.weight_sum,"aggregate mean")
    old=pd.read_csv(files["baseline"],parse_dates=["valid_time"]).set_index(TKEY[1:]).sort_index()
    new=t[t.scenario=="B0"].set_index(TKEY[1:]).sort_index()
    if not old.index.equals(new.index):
        raise ValueError("B0 keys differ from stage 03")
    for col in ["weighted_sum","weight_sum","valid_pairs"]:
        close(new[col],old[col],"B0 "+col,atol=0 if col=="valid_pairs" else 1e-6,rtol=0 if col=="valid_pairs" else 1e-8)
    # Compare stage-05 diagnostic and stage-03 scoring mappings, without altering either.
    m=pd.read_csv(files["baseline_meta"],dtype={"station":str}).set_index("station")
    n=pd.read_csv(files["scenario_meta"],dtype={"station":str}).set_index("station").loc[m.index]
    mapping=[]
    for label,q in [("0.99","099"),("0.999","0999")]:
        v=m[f"threshold_{label}"].to_numpy(float); w=n[f"q{q}_native"].to_numpy(float)
        same=np.isclose(v,w,atol=1e-10,rtol=1e-10)
        grid_same=np.isclose(m[f"grid_latitude_{label}"],n.grid_latitude)&np.isclose(m[f"grid_longitude_{label}"]%360,n.grid_longitude%360)
        mapping.append({"quantile":label,"stations":len(m),"native_threshold_matches":int(same.sum()),
                        "grid_coordinate_matches":int(grid_same.sum()),"max_native_difference":float(np.max(np.abs(v-w)))})
    import xarray as xr
    units={}
    for k in ("clim99","clim999"):
        with xr.open_dataarray(files[k]) as a:
            units[k]={"attrs":{str(k):str(v) for k,v in a.attrs.items()},
                      "dtype":str(a.dtype),"median_native":float(a.median(skipna=True))}
    audit={"full_run":True,"stage06_score_rows":len(t),"aggregate_rows":len(s),"dm_rows":len(d),
           "paired_effect_rows":len(e),"stage03_B0_parity":True,"reconstruction_match_fraction":rec_report["match_fraction"],
           "reconstruction_mismatch_cells":rec_report["all_cell_mismatch"],"threshold_mapping":mapping,
           "climate_archive_metadata":units,"climatology_units_verified":run["climatology_units_verified"],
           "historical_metadata_verified":run["historical_metadata_verified"],
           "exact_publication_reproduction_verified":run["exact_publication_reproduction_verified"],
           "source_sha256":{k:hash_file(v) for k,v in files.items()}}
    return t,s,d,e,o,audit


def build_contrasts(t,d,e):
    """Reconstruct equal-time DM contrasts and paired policy effects.
    Joint family: 576 reconstructed-policy model contrasts + 504 policy effects.
    B0 excluded: it is a separate data-vintage comparison.
    """
    series={}
    for (metric,lead),sub in t.groupby(["metric","lead_hours"],sort=True):
        p=sub.pivot(index="valid_time",columns=["scenario","model"],values="station_mean").sort_index()
        for g,h in PAIRS:
            pair=f"{g}_minus_{h}"
            b1=p[("B1",g)]-p[("B1",h)]
            for k in LABELS:
                v=p[(k,g)]-p[(k,h)]
                series[("model_difference",k,metric,pair,int(lead))]=v
                if k!="B1":
                    series[("policy_effect",k,metric,pair,int(lead))]=v-b1
    x=pd.DataFrame(series).sort_index()
    x.columns=pd.MultiIndex.from_tuples(x.columns,names=["estimand",*KEY])
    # Verify the exact estimands used in Notebook 06, not the pooled aggregate scores.
    dm=d.set_index(KEY)
    eff=e[e.block_days==7].set_index(KEY)
    for col in x:
        typ,*key=col
        a=x[col].dropna()
        old=dm.loc[tuple(key)] if typ=="model_difference" else eff.loc[tuple(key)]
        close(a.mean(),old["mean" if typ=="model_difference" else "mean_delta_vs_B1"],str(col))
        if len(a)!=old.paired_times:
            raise ValueError(f"Paired time count differs: {col}")
    return x


def joint_bootstrap(x,days,n_draws=10000,seed=20261203):
    """Nonoverlapping calendar blocks, shared multinomial resamples.
    Approximate simultaneous 99% max-standardized bootstrap bands over one
    joint family. Use fixed bootstrap SE for scaling, not a nested bootstrap-t.
    Retain missing-time denominators. Degenerate contrasts are reported as
    non-testable (not significant); no zero-variance claims.
    """
    x=x.loc[:,x.columns.get_level_values("scenario")!="B0"]
    arr=x.to_numpy(float)
    if not ((x.index>=START)&(x.index<=END)).all():
        raise ValueError("Time outside bootstrap calendar")
    ix=((x.index-START).days//days).to_numpy()
    nb=int((END-START).days//days)+1
    sums=np.zeros((nb,arr.shape[1])); counts=np.zeros_like(sums)
    np.add.at(sums,ix,np.where(np.isfinite(arr),arr,0.))
    np.add.at(counts,ix,np.isfinite(arr).astype(float))
    total=counts.sum(axis=0)
    mean=np.divide(sums.sum(axis=0),total,out=np.full(len(total),np.nan),where=total>0)
    occupied=(counts>0).sum(axis=0)
    centered=sums-counts*mean
    rng=np.random.default_rng(seed+days)
    dev=np.empty((n_draws,len(total)),dtype=np.float64)
    for start in range(0,n_draws,250):
        size=min(250,n_draws-start)
        w=rng.multinomial(nb,np.full(nb,1/nb),size=size).astype(float)
        den=w@counts
        dev[start:start+size]=np.divide(w@centered,den,out=np.full((size,len(total)),np.nan),where=den>0)
    se=np.nanstd(dev,axis=0,ddof=1)
    eligible=(occupied>=10)&np.isfinite(mean)&np.isfinite(se)&(se>1e-12)&np.isfinite(dev).all(axis=0)
    if not eligible.any():
        raise ValueError("No bootstrap-eligible contrasts")
    maximum=np.max(np.abs(dev[:,eligible]/se[eligible]),axis=1)
    critical=float(np.quantile(maximum,.99,method="higher"))
    p=np.full(len(total),np.nan)
    p[eligible]=(1+(maximum[:,None]>=np.abs(mean[eligible]/se[eligible])).sum(axis=0))/(n_draws+1)
    lo=np.where(eligible,mean-critical*se,np.nan)
    hi=np.where(eligible,mean+critical*se,np.nan)
    out=x.columns.to_frame(index=False)
    out=out.assign(block_days=days,paired_times=total.astype(int),occupied_blocks=occupied,
                   estimate=mean,bootstrap_se=se,eligible=eligible,simul_lower=lo,simul_upper=hi,
                   max_adjusted_p=p,simul_nonzero=eligible&((lo>0)|(hi<0)))
    return out,{"block_days":days,"draws":n_draws,"family_size":len(total),
                "eligible":int(eligible.sum()),"max_standardized_critical":critical,
                "nonzero":int(out.simul_nonzero.sum())}


def self_test():
    rng=np.random.default_rng(12)
    times=pd.date_range("2022-01-01",periods=300,freq="D")
    cols=pd.MultiIndex.from_tuples([("policy_effect","Q1","crps","test",6),
                                    ("policy_effect","Q2","crps","test",6)],
                                   names=["estimand",*KEY])
    x=pd.DataFrame(np.column_stack([2+rng.normal(0,.1,300),np.zeros(300)]),index=times,columns=cols)
    a,_=joint_bootstrap(x,7,n_draws=500)
    assert bool(a.iloc[0].simul_nonzero) and not bool(a.iloc[1].eligible)
    assert a.iloc[0].simul_lower>0 and a.iloc[0].simul_lower<a.iloc[0].estimate<a.iloc[0].simul_upper
    return True


def result_tables(s,d,e,o,joint,out):
    # DM intervals remain the original marginal inference; distinguish joint bands.
    q=joint[joint.estimand=="policy_effect"]
    q7=q[q.block_days==7].set_index(KEY)
    q14=q[q.block_days==14].set_index(KEY)
    both=(q7.simul_nonzero&q14.simul_nonzero)&(np.sign(q7.estimate)==np.sign(q14.estimate))
    marginal=e.assign(nonzero=(e.ci_lower>0)|(e.ci_upper<0)).pivot(index=KEY,columns="block_days",values="nonzero")
    m=joint[joint.estimand=="model_difference"]
    m7=m[m.block_days==7].set_index(KEY); m14=m[m.block_days==14].set_index(KEY)
    def winner(a):
        return np.where(a.simul_upper<0,"GraphCast better",np.where(a.simul_lower>0,"HRRR better","inconclusive"))
    w7=pd.Series(winner(m7),index=m7.index)
    w14=pd.Series(winner(m14),index=m14.index)
    stable=w7.where(w7==w14,"inconclusive")
    rows=[]
    for _,r in d.iterrows():
        k=tuple(r[z] for z in KEY)
        control=("B1",*k[1:])
        a=r.to_dict()
        a["joint_winner_both_lengths"]=stable.get(k,"not tested")
        a["joint_B1_winner_both_lengths"]=stable.get(control,"not tested")
        a["paired_marginal_nonzero_both"]=bool(marginal.loc[k].all()) if k in marginal.index else False
        a["paired_joint_nonzero_both"]=bool(both.get(k,False))
        a["opposite_DM_winners"]=r.conclusion in ("GraphCast better","HRRR better") and r.B1_conclusion in ("GraphCast better","HRRR better") and r.conclusion!=r.B1_conclusion
        a["opposite_joint_winners"]=a["joint_winner_both_lengths"] in ("GraphCast better","HRRR better") and a["joint_B1_winner_both_lengths"] in ("GraphCast better","HRRR better") and a["joint_winner_both_lengths"]!=a["joint_B1_winner_both_lengths"]
        a["joint_supported_reversal"]=a["opposite_joint_winners"] and a["paired_joint_nonzero_both"]
        rows.append(a)
    cases=pd.DataFrame(rows)
    cases.to_csv(out/"comparison_audit.csv",index=False)
    fields=["mean_ranking_reversed","conclusion_changed","opposite_DM_winners","paired_marginal_nonzero_both",
            "paired_joint_nonzero_both","opposite_joint_winners","joint_supported_reversal"]
    counts=cases.groupby("scenario")[fields].sum().reindex(LABELS).reset_index()
    counts.to_csv(out/"policy_inference_summary.csv",index=False)
    ranges=s.groupby(["scenario","metric"]).pct_delta_vs_B1.agg(["min","median","max"]).reset_index()
    ranges.to_csv(out/"score_sensitivity_ranges.csv",index=False)
    obs=o.copy(); base=obs.set_index("scenario").loc["B1"]
    obs["valid_change_pct"]=100*(obs.valid_cells/base.valid_cells-1)
    obs["removed_pct_B1"]=100*obs.removed_vs_B1/base.valid_cells
    obs["extreme_removed_pct_B1"]=100*obs.B1_extreme_0999_removed/base.extreme_0999
    obs["extreme_share_pct"]=100*obs.extreme_0999/obs.valid_cells
    obs.to_csv(out/"observation_selection_summary.csv",index=False)
    return cases,counts,ranges,obs


def figures(d,s,obs,cases,joint,out):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"savefig.bbox":"tight"})
    def save(fig,name):
        for ext in ("pdf","png"):
            fig.savefig(out/f"{name}.{ext}",dpi=300)
        plt.close(fig)
    # F1: selection vs completeness; label observation domain, not verification sample.
    x=obs.set_index("scenario").loc[["C240","C270","B1","C330","C360"]]
    fig,ax=plt.subplots(figsize=(6.5,3.4),layout="constrained")
    ax.plot([240,270,300,330,360],100*x.valid_fraction,"o-",color=COLORS["B1"])
    ax.set(xlabel="Minimum valid minutes per 6 h",ylabel="Valid observation cells (%)",xticks=[240,270,300,330,360])
    ax.axvline(300,color=".6",ls="--",lw=1)
    ax2=ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot([240,270,300,330,360],x.extreme_share_pct,"s--",color=COLORS["C360"])
    ax2.set_ylabel("Share above local q99.9 (%)",color=COLORS["C360"])
    save(fig,"fig01_completeness_selection")
    # F2: magnitude of score changes across all models and leads.
    fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    policies=list(POLICIES[1:])
    for ax,metric in zip(axes,METRICS):
        sub=s[s.metric==metric]
        for i,k in enumerate(policies):
            v=sub[sub.scenario==k].pct_delta_vs_B1
            ax.plot([v.min(),v.max()],[i,i],color=COLORS[k],lw=2)
            ax.plot(v.median(),i,"o",color=COLORS[k],ms=4)
        ax.axvline(0,color=".5",lw=.8)
        ax.set(title=METRIC_LABEL[metric],xlabel="Score change vs B1 (%)",yticks=range(len(policies)),yticklabels=policies)
        ax.invert_yaxis()
    save(fig,"fig02_score_sensitivity")
    # F3: model differences and marginal original DM bands for B1/C360.
    fig,axes=plt.subplots(3,3,figsize=(11,8),layout="constrained")
    for i,metric in enumerate(METRICS):
        for j,pair in enumerate(PAIR_LABEL):
            ax=axes[i,j]
            z=d[(d.metric==metric)&(d.comparison==pair)]
            for k in POLICIES:
                v=z[z.scenario==k].sort_values("lead_hours")
                ax.plot(v.lead_hours,v["mean"],color=COLORS[k],lw=1.8 if k in ("B1","C360") else .8,
                        alpha=1 if k in ("B1","C360") else .55,label=k)
                if k in ("B1","C360"):
                    ax.fill_between(v.lead_hours,v.ci_lower,v.ci_upper,color=COLORS[k],alpha=.10)
            ax.axhline(0,color=".6",lw=.8); ax.set_xticks([6,18,30,42,48])
            if i==0: ax.set_title(PAIR_LABEL[pair],fontsize=9)
            if j==0: ax.set_ylabel(METRIC_LABEL[metric]+"\nGraphCast − HRRR")
            if i==2: ax.set_xlabel("Lead time (h)")
    axes[0,2].legend(ncol=2,fontsize=7,frameon=False)
    save(fig,"fig03_model_comparisons")
    # F4: marginal vs joint-supported changes.
    q=cases[cases.scenario.isin(POLICIES[1:])].groupby("scenario")[["paired_marginal_nonzero_both","paired_joint_nonzero_both"]].sum().reindex(POLICIES[1:])
    fig,ax=plt.subplots(figsize=(6.5,3.5),layout="constrained")
    ix=np.arange(len(q))
    ax.bar(ix-.18,q.iloc[:,0],.36,label="Marginal 99%, both lengths",color="#8CB9D6")
    ax.bar(ix+.18,q.iloc[:,1],.36,label="Joint 99%, both lengths",color="#0072B2")
    ax.set(xticks=ix,xticklabels=q.index,ylabel="Nonzero policy effects (of 72)",ylim=(0,76)); ax.legend(frameon=False)
    save(fig,"fig04_multiplicity")
    # F5: explicitly selected post-hoc diagnostic case (not preregistered).
    z=joint[(joint.metric=="crps")&(joint.comparison=="graph1_minus_hrrr1")&(joint.lead_hours==42)]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained")
    for ax,typ,sc in [(axes[0],"model_difference",["B1","C360"]),(axes[1],"policy_effect",["C360"])]:
        u=z[(z.estimand==typ)&z.scenario.isin(sc)].sort_values(["scenario","block_days"])
        for i,(_,r) in enumerate(u.iterrows()):
            ax.plot(r.estimate,i,"o",color=COLORS[r.scenario])
            if r.eligible:
                ax.plot([r.simul_lower,r.simul_upper],[i,i],color=COLORS[r.scenario])
        ax.set(yticks=range(len(u)),yticklabels=[f"{r.scenario}, {r.block_days} d" for r in u.itertuples()],
               xlabel="Score difference" if typ=="model_difference" else "Change in difference vs B1")
        ax.axvline(0,color=".5",lw=.8)
    save(fig,"fig05_c360_case_joint_intervals")


def run_final(project,output,n_draws=10000):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    if n_draws<10000:
        raise ValueError("Full final analysis requires at least 10000 joint draws")
    assert self_test()
    t,s,d,e,o,audit=load_audit(project)
    print("Input audit passed; reconstructing paired contrasts",flush=True)
    x=build_contrasts(t,d,e)
    results=[]; info=[]
    for days in (7,14):
        print(f"Joint inference: {days}-day blocks",flush=True)
        j,r=joint_bootstrap(x,days,n_draws=n_draws)
        if len(j)!=1080: raise ValueError("Unexpected joint family size")
        results.append(j); info.append(r)
    joint=pd.concat(results,ignore_index=True)
    joint.to_csv(out/"joint_bootstrap_results.csv",index=False)
    cases,counts,ranges,obs=result_tables(s,d,e,o,joint,out)
    figures(d,s,obs,cases,joint,out)
    audit.update({"version":VERSION,"synthetic_test_passed":True,"bootstrap":info,
                  "family":"576 model differences + 504 paired policy effects, B0 excluded; joint within each block length",
                  "interpretation":"Post-hoc approximate max-standardized bootstrap; nonoverlapping calendar blocks; dependence across blocks may remain. Both-length requirement is sensitivity, not independent replication.",
                  "score_estimands":"Pooled weighted score vs equal-time model difference; do not conflate.",
                  "QC_note":"Six-hour exploratory screening; no independent error labels; support varies spatially.",
                  "limitations":["Historical station metadata unverified","Exact numeric comparison with original publication unverified",
                  "Climatology units require independent verification when attributes absent",
                  "No station-level separation of sample selection and density weight redistribution from aggregate inputs",
                  "One study domain, variable, period and model pair family; post-hoc case selection"],
                  "publication_ready":False,
                  "forecast_rescoring_performed":False})
    atomic_json(out/"final_analysis_summary.json",audit)
    return counts,cases,ranges,obs,audit
