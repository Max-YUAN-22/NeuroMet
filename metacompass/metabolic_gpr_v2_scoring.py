"""Donor-median target scoring with paired resampling shared across assay panels."""
from dataclasses import replace

import numpy as np

from metacompass.metabolic_program_compare import (
    checked_prediction, donor_draws, grade_panel, interval, macro, study_groups,
)
from metacompass.metabolic_target_audit import donor_measurement
from metacompass.v71_train import correlation


def summarize(contract, panels, predictions, seed_predictions, mapping, seeds, nboot=2000):
    names = [p.name for p in panels]
    studies = study_groups(contract,names)
    merged = {}
    for p in panels:
        donor,y = donor_measurement(p.y_fit,p.fit_donors)
        # For duplicate profiles, aggregate prediction for each target using
        # the same observed profiles as the outcome. Keep missingness explicit.
        def per_donor(x):
            return donor_measurement(np.where(np.isfinite(p.y_fit),x,np.nan),p.fit_donors)[1]
        merged[p.name] = (donor,y,{k:per_donor(v) for k,v in predictions[p.name].items()},
                          {s:{k:per_donor(v) for k,v in mat.items()} for s,mat in seed_predictions[p.name].items()})
    draws,sizes=donor_draws({k:v[0] for k,v in merged.items()},studies,nboot,3019)
    methods=sorted(set.intersection(*(set(x[2]) for x in merged.values()))-{"ridge"})
    result={}
    for name in methods:
        points={}
        for panel in panels:
            d,y,pred,variants=merged[panel.name]
            pair_support = (np.isfinite(y)&np.isfinite(pred[name])&np.isfinite(pred["ridge"])).sum(0)>=8
            truth_mask=np.isfinite(y)
            # Identical assessed profiles for both methods and all three seeds.
            valid = truth_mask & np.isfinite(pred[name]) & np.isfinite(pred["ridge"])
            for s in seeds:
                valid &= np.isfinite(variants[s][name]) & np.isfinite(variants[s]["ridge"])
            pair_support &= valid.sum(0)>=8
            rows=mapping[panel.name]
            known=np.array([r["strict_endpoint"] for r in rows])
            mapped=np.array([r["strict_biological_mapping"] for r in rows])
            targets = {}
            for endpoint,mask in (("all",np.ones(len(rows),bool)),("strict",known),("mapped",mapped)):
                eligible=pair_support&mask
                if not eligible.any():
                    continue
                mixed=np.where(valid,y,np.nan)
                candidate=checked_prediction(donor=d,profile_row=np.arange(len(d)),target=panel.targets,
                    identity=panel.identity,truth=mixed,predicted=np.where(valid,pred[name],0.),supported=eligible)
                ref=replace(candidate,predicted=np.where(valid,pred["ridge"],0.))
                out=grade_panel({3019:candidate},{3019:ref},draws[panel.name],True)
                left,right=out["rho"]["left"][0],out["rho"]["right"][0]
                info={"mean":float(left.mean()),"median":float(np.median(left)),
                      "ridge_mean":float(right.mean()),"ridge_median":float(np.median(right)),
                      "paired_ci95":interval(out["delta_bootstrap"]),
                      "targets":int(eligible.sum()),"observations":int(valid[:,eligible].sum()),
                      "donors":int(valid[:,eligible].any(1).sum()),
                      "seeds":{str(s):correlation(mixed[:,eligible], variants[s][name][:,eligible])["rho"] for s in seeds}}
                if endpoint=="all":
                    info["by_target"]=[{"index":int(panel.targets[j]),"model":float(l),"ridge":float(r),
                                        "n":int(valid[:,j].sum()),"identity":str(panel.identity[j]),
                                        "imputation":rows[j]["imputation_status"]}
                                       for j,l,r in zip(np.flatnonzero(eligible),left,right,strict=True)]
                targets[endpoint]=(info,out["delta_bootstrap"])
            points[panel.name]=targets
        def section(endpoint, active):
            entries={p:points[p][endpoint] for p in active if endpoint in points[p]}
            def collapse(field):
                return macro({p:v[0][field] for p,v in entries.items()},list(entries),
                              contract["task_by_panel"],contract["selection_weights"])
            effects={p:v[1] for p,v in entries.items()}
            ci=macro(effects,list(entries),contract["task_by_panel"],contract["selection_weights"])
            return {"model":collapse("mean"),"ridge":collapse("ridge_mean"),"panel_median_macro":collapse("median"),
                    "reference_panel_median_macro":collapse("ridge_median"),
                    "ci":{k:interval(v) for k,v in ci.items()}}
        result[name]={ep:section(ep,names) | {
            "studies":{s:section(ep,[p for p in names if studies[p]==s]) for s in sizes},
            "panels":{p:v[ep][0] for p,v in points.items() if ep in v}}
            for ep in ("all","strict","mapped")}
        result[name]["leave_skcm_out"]=section("all",[p for p in names if studies[p]!="CPTAC-SKCM"])
    return {"methods":result,"donor_bootstrap_within_study":nboot,
            "donors_by_study":sizes,"median_definition":"macro of per-panel target medians, for descriptive comparison"}


def mapped_contrasts(contract, panels, predictions, mapping, comparisons, nboot=2000):
    active=[p for p in panels if any(r["strict_biological_mapping"] for r in mapping[p.name])]
    donors={p.name:np.unique(p.fit_donors) for p in active}
    studies=study_groups(contract,list(donors))
    draws,_=donor_draws(donors,studies,nboot,3019)
    result={}
    for candidate, control in comparisons:
        left,right,delta={}, {}, {}
        count=0
        for panel in active:
            a,b=(predictions[panel.name][m] for m in (candidate,control))
            y=panel.y_fit
            valid=np.isfinite(y)&np.isfinite(a)&np.isfinite(b)
            donor,truth=donor_measurement(np.where(valid,y,np.nan),panel.fit_donors)
            eligible=np.array([r["strict_biological_mapping"] for r in mapping[panel.name]])
            eligible &= np.isfinite(truth).sum(0)>=8
            if not eligible.any():
                continue
            a,b=[donor_measurement(np.where(valid,z,np.nan),panel.fit_donors)[1] for z in (a,b)]
            seed=3019
            first=checked_prediction(donor=donor,profile_row=np.arange(len(donor)),target=panel.targets,
                 identity=panel.identity,truth=truth,predicted=np.nan_to_num(a),supported=eligible)
            other=replace(first,predicted=np.nan_to_num(b))
            paired=grade_panel({seed:first},{seed:other},draws[panel.name],True)
            count+=paired["q"]
            left[panel.name]=paired["rho"]["left"].mean()
            right[panel.name]=paired["rho"]["right"].mean()
            delta[panel.name]=paired["delta_bootstrap"]
        def combine(values):
            return macro(values,list(left),contract["task_by_panel"],contract["selection_weights"])["metabolite"]
        l,r=combine(left),combine(right)
        result[f"{candidate}:{control}"]={"candidate":l,"control":r,"targets":count,
                    "delta":l-r,"donor_paired_ci95":interval(combine(delta))}
    return result


def main():
    import argparse
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from data_pipeline.download import file_digest
    from metacompass.metabolic_published_protocol import protocol, read_mapping
    from metacompass.v71_data import json_write

    parser=argparse.ArgumentParser(description="Directly compare GPR v2 with its mapped controls on existing OOF predictions.")
    for name in ("release","scope","mapping","predictions","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    contract,panels,_=protocol(args.release,args.scope)
    mapping=read_mapping(args.mapping,args.scope)["panels"]
    comparisons=(("hierarchical","matched_random_graph"),("hierarchical","frozen_v1_pathway"),
        ("hierarchical","ordinary_local"),("reaction_features","reaction_random_graph"),
        ("reaction_features","reaction_raw_local"),("adaptive","matched_random_graph"),
        ("adaptive","matched_nonbiological"),("adaptive","ordinary_local"))
    methods={m for pair in comparisons for m in pair}
    predictions={}
    for panel in panels:
        with np.load(args.predictions/f"{panel.name}.npz",allow_pickle=False) as f:
            if not (np.array_equal(f["rows"],panel.fit_rows) and np.array_equal(f["targets"],panel.targets)):
                raise ValueError("Archived prediction coordinates differ from the frozen split")
            predictions[panel.name]={m:f[m] for m in methods}
    with threadpool_limits(4):
        result=mapped_contrasts(contract,panels,predictions,mapping,comparisons)
    json_write(args.out,{"score":"strict mapped SKCM target coordinates, paired OOF donor bootstrap",
        "methods":result,"source_sha256":file_digest(Path(__file__)),
        "mapping_sha256":file_digest(args.mapping),"bootstrap_draws":2000})


if __name__=="__main__":
    main()
