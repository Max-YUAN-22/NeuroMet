"""Aggregate private cross-fit query predictions in assay units with common support."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import score
from metacompass.metabolic_program_compare import checked_prediction, donor_draws, grade_panel, interval, macro, study_groups
from metacompass.v71_data import json_write

AXES = ("truth", "donor", "rows", "targets", "identity")


def align_arms(dirs, panel, suffix=""):
    source = [path/f"{panel}{suffix}.npz" for path in dirs]
    if not all(p.exists() for p in source):
        return None
    loaded = []
    for p in source:
        with np.load(p,allow_pickle=False) as arrays:
            loaded.append({k:arrays[k] for k in arrays.files})
    keys = set.intersection(*(set(a) for a in loaded))
    first = loaded[0]
    if any(not np.array_equal(a[k],first[k],equal_nan=(k=="truth"))
           for a in loaded[1:] for k in AXES):
        raise ValueError(f"Arm predictions are not aligned for {panel}")
    if "ridge" in keys and any(not np.allclose(a["ridge"],first["ridge"],equal_nan=True,atol=1e-6)
                               for a in loaded[1:]):
        raise ValueError("Final-fit Ridge differs across cross-fitting arms")
    return {k:(first[k] if k in AXES or k=="ridge" else np.stack([a[k] for a in loaded]).mean(0))
            for k in sorted(keys)}


def collect(where, scope, report, scheme, modality, config, group, *, partial=False, frozen=False,
            seeds=None, outer_folds=None, confirmed_audit=None, peer_scheme=None):
    os.umask(0o077)
    contract=json.loads(scope.read_text())
    panels=contract["metabolism_development_panels"]
    tasks,weights=contract["task_by_panel"],contract["selection_weights"]
    confirmed={}
    if confirmed_audit is not None:
        audit=json.loads(confirmed_audit.read_text())
        if audit["scope_sha256"]!=file_digest(scope) or set(panels)!=set(audit["studies"]):
            raise ValueError("Confirmed-identity audit does not match the frozen panel scope")
        confirmed={p:[item["feature_index"] for item in audit["studies"][p]["targets"]
                      if item["verified_metabolite_endpoint"]] for p in panels}
    complete=defaultdict(dict)
    eta_choices=defaultdict(lambda: defaultdict(list))
    jobs, discarded = [], []
    for stem in sorted((where/group).glob("*")):
        if not stem.is_dir():
            continue
        outer, arms, seed, partition, regime, settings=stem.name.split(":")
        if int(arms)!=scheme or (modality,config)!=(regime,settings) or (seeds and int(seed) not in seeds):
            continue
        if outer_folds and int(outer) not in outer_folds:
            continue
        paths=[stem/str(i)/"residual" for i in range(scheme)]
        needed="frozen-kernels.json" if frozen else "residual.json"
        done=[p for p in paths if (p/needed).is_file()]
        if len(done)!=scheme:
            discarded.append(stem.name)
            continue
        if not done:
            continue
        complete[int(seed),int(partition)][int(outer)]=done
        for p in done:
            info=json.loads((p/needed).read_text())
            receipt={"run":str(p.parent.relative_to(where)), "receipt_sha256":file_digest(p/needed),
                     "outer_fold":int(outer),"seed_partition":[int(seed),int(partition)]}
            if frozen:
                receipt["kernel_fit"]=info["panels"]
            else:
                receipt["encoder"]={k:info["encoder"][k] for k in ("nested","fit_donor_sha256","data","settings")}
                receipt["encoder_sha256"]=info["encoder_sha256"]
                receipt["calibration_stats"]=info["calibration_stats"]
                for key in ("sources", "residual_source_sha256", "head_source_sha256"):
                    if key in info:
                        receipt[key]=info[key]
                if "common_anchor_replay" in info:
                    receipt["common_anchor_replay"]=info["common_anchor_replay"]
                receipt["device"]=info["device"]
                receipt["peak_gpu_bytes"]=info["peak_gpu_bytes"]
                learning=p.parent/"posttrain/learning.json"
                if not learning.is_file() and group=="target-heads":
                    learning=where/"residual"/p.parent.parent.name/p.parent.name/"posttrain/learning.json"
                if not learning.is_file() and "common_anchor_replay" in info:
                    learning=where/"capacity"/p.parent.parent.name/p.parent.name/"posttrain/learning.json"
                if learning.is_file():
                    log=json.loads(learning.read_text())
                    receipt["supervised_training"]={k:log[k] for k in ("environment","history","best")}
            jobs.append(receipt)
    combined={}
    outer_points={}
    shared_folds = set.intersection(*(set(folds) for folds in complete.values())) if complete else set()
    selected={}
    for seed,folds in complete.items():
        if len(folds)!=3 and not partial:
            discarded.append(f"{seed}: {len(folds)}/3 folds")
            continue
        if partial:
            folds={fold:paths for fold,paths in folds.items() if fold in shared_folds}
        if folds:
            selected[seed]=folds
    unavailable={}
    suffix=".frozen" if frozen else ""
    for (seed,partition),folds in selected.items():
        for fold, paths in folds.items():
            compared=list(paths)
            if peer_scheme is not None:
                peer=f"{fold}:{peer_scheme}:{seed}:{partition}:{modality}:{config}"
                peer_paths=[where/group/peer/str(i)/"residual" for i in range(peer_scheme)]
                if not all((path / needed).is_file() for path in peer_paths):
                    raise ValueError(f"Unfinished peer cross-fitting coverage for {peer}")
                compared.extend(peer_paths)
            for panel in panels:
                if not all((path / f"{panel}{suffix}.npz").is_file() for path in compared):
                    unavailable.setdefault((fold,panel),[]).append([seed,partition])
    for seed,folds in selected.items():
        combined[seed]={}
        outer_points[str(seed)]={}
        for panel in panels:
            fold_predictions=[]
            for k,paths in sorted(folds.items()):
                if (k,panel) in unavailable:
                    continue
                result=align_arms(paths,panel,suffix)
                if result is not None:
                    fold_predictions.append(result)
                    control="calibration_raw_ridge" if frozen else "ridge"
                    stats={}
                    for method,a in result.items():
                        if method in AXES:
                            continue
                        valid=(np.isfinite(a).all(0) & np.isfinite(result[control]).all(0) &
                               (np.isfinite(result["truth"]).sum(0)>=8))
                        if confirmed:
                            valid &= np.isin(result["targets"],confirmed[panel])
                        truth=result["truth"][:,valid]
                        scores=[correlation_score(truth, z[:,valid], result["identity"][valid])
                                for z in (a,result[control])]
                        stats[method]={"model":scores[0],"ridge":scores[1]}
                    outer_points[str(seed)].setdefault(str(k),{})[panel]=stats
            if not fold_predictions or (len(fold_predictions)!=len(folds) and not partial):
                continue
            keys=set.intersection(*(set(p) for p in fold_predictions))
            outcome={k:(fold_predictions[0][k] if k in ("targets","identity")
                       else np.concatenate([p[k] for p in fold_predictions])) for k in keys}
            order=np.argsort(outcome["rows"])
            if len(set(outcome["rows"]))!=len(order):
                raise ValueError("Duplicate query row across outer folds")
            donor_map={}
            for k,p in enumerate(fold_predictions):
                for donor in set(p["donor"]):
                    if donor_map.setdefault(donor,k)!=k:
                        raise ValueError("Repeated donor assigned to multiple outer folds")
            combined[seed][panel]={k:v if k in ("targets","identity") else v[order] for k,v in outcome.items()}
    if not combined:
        raise ValueError("No scoreable complete seed/partition combinations")
    jobs = [job for job in jobs if str(tuple(job["seed_partition"])) in outer_points and
            str(job["outer_fold"]) in outer_points[str(tuple(job["seed_partition"]))]]
    for job in jobs:
        for method, values in job.get("calibration_stats",{}).items():
            for grouping, option in values["inner_choices"].items():
                eta_choices[method][grouping].append(option[1])
    active = sorted(set.intersection(*(set(data) for data in combined.values())))
    if not active:
        raise ValueError("No common panels across available runs")
    studies=study_groups(contract,active)
    first=next(iter(combined.values()))
    draws,sizes=donor_draws({p:first[p]["donor"] for p in active},studies,2000,3019)
    all_keys=set.intersection(*(set(a[p]) for a in combined.values() for p in active))
    reference="calibration_raw_ridge" if frozen else "ridge"
    methods, coverage = {}, {}
    for method in sorted(all_keys-set(AXES)):
        observations, cis, effects, panel_results = {}, {}, {}, {}
        for panel in active:
            base=first[panel]
            values={seed:content[panel] for seed,content in combined.items()}
            common = np.isfinite(base["truth"]).sum(0)>=8
            if confirmed:
                common &= np.isin(base["targets"],confirmed[panel])
            for a in values.values():
                if any(not np.array_equal(a[k],base[k],equal_nan=k=="truth") for k in AXES):
                    raise ValueError("Outer query axes differ across seeds")
                common &= np.isfinite(a[reference]).all(0)&np.isfinite(a[method]).all(0)
            pred={k:checked_prediction(donor=v["donor"],profile_row=v["rows"],target=v["targets"],
                   truth=v["truth"],identity=v["identity"],supported=common,predicted=v[method])
                  for k,v in values.items()}
            control={k:replace(pred[k],predicted=v[reference]) for k,v in values.items()}
            grade=grade_panel(pred,control,draws[panel],True)
            if grade is None:
                observations[panel]=cis[panel]=effects[panel]=None
                continue
            measurements=np.isfinite(base["truth"][:,common])
            i,j=np.triu_indices(len(measurements),k=1)
            eligible=(measurements[i]&measurements[j]&(base["donor"][i]!=base["donor"][j])[:,None] &
                      (base["truth"][i][:,common]!=base["truth"][j][:,common])).sum(0)
            keys, row_group=np.unique(base["donor"],return_inverse=True)
            observed_donors=np.zeros((len(keys),measurements.shape[1]),bool)
            np.logical_or.at(observed_donors,row_group,measurements)
            coverage.setdefault(method,{})[panel]={
                "targets":base["targets"][common].tolist(),
                "observations":measurements.sum(0).tolist(),"ranking_pairs":eligible.tolist(),
                "unique_donors":observed_donors.sum(0).tolist()}
            for name,key in ((observations,"left"),(cis,"right")):
                name[panel]=grade["rho"][key].mean(1)
            effects[panel]=grade["delta_bootstrap"]
            panel_results[panel]={
                "rho_by_seed": observations[panel].tolist(), "ridge_rho_by_seed":cis[panel].tolist(),
                "observations":grade["observations"], "targets": grade["q"],
                "identity": {str(k): {
                    "targets":int((grade["identity"] == k).sum()),
                    "model":float(grade["rho"]["left"][:,grade["identity"] == k].mean()),
                    "ridge":float(grade["rho"]["right"][:,grade["identity"] == k].mean())}
                    for k in np.unique(grade["identity"])}}
        def summary(table, names):
            return {k:None if v is None else {"mean":float(np.mean(v)),
                                             "seed_sd":float(np.std(v,ddof=1)) if np.size(v)>1 else None,
                                             "seed_values":np.asarray(v).tolist()}
                    for k,v in macro(table,names,tasks,weights).items()}
        def paired_summary(names):
            return {"model":summary(observations,names),"ridge":summary(cis,names),
                    "ci95_delta":{k:interval(x) for k,x in macro(effects,names,tasks,weights).items()}}
        without_skcm=[p for p in active if studies[p]!="CPTAC-SKCM"]
        methods[method]={"model":summary(observations,active),"ridge_same_support":summary(cis,active),
                          "ci95_delta":{k:interval(x) for k,x in macro(effects,active,tasks,weights).items()},
                          "leave_skcm_out":summary(observations,without_skcm),
                          "paired_leave_skcm_out":paired_summary(without_skcm),
                          "paired_study_specific":{group:paired_summary([p for p in active if studies[p]==group])
                                                   for group in sizes},
                          "study_specific":{group:summary(observations,[p for p in active if studies[p]==group])
                                            for group in sizes},"panels":panel_results}
    fold_macros={}
    for seed, fold_reports in outer_points.items():
        fold_macros[seed]={}
        for fold, results in fold_reports.items():
            fold_macros[seed][fold]={}
            for method in sorted(set.intersection(*(set(v) for v in results.values()))):
                scores={field:macro({p:v[method][field] for p,v in results.items()},
                                   list(results),tasks,weights) for field in ("model","ridge")}
                scores["delta"]={k:None if v is None else v-scores["ridge"][k]
                                 for k,v in scores["model"].items()}
                fold_macros[seed][fold][method]=scores
    eta={method:{kind:{"zero":sum(v==0 for v in values),"total":len(values),
                       "counts":{str(i):values.count(i) for i in (0.,.25,.5,1.)}}
                 for kind,values in items.items()} for method,items in eta_choices.items()}
    json_write(report,{"scope_sha256":file_digest(scope),"source_sha256":file_digest(Path(__file__)),
                       "confirmed_identity_audit_sha256":file_digest(confirmed_audit) if confirmed else None,
                       "assessment":"original fitting nested CV; donor bootstrap within observed studies",
                       "complete":not partial,"seed_partitions":[list(s) for s in combined],"fold_breakdown":outer_points,
                       "donors_by_study":sizes,"methods":methods,"skipped":discarded,
                       "macro_by_outer_fold":fold_macros,"eta_selection":eta,
                       "peer_scheme":peer_scheme,"unavailable_panel_folds":[
                           {"outer_fold":k,"panel":p,"seed_partitions":s}
                           for (k,p),s in sorted(unavailable.items())],
                       "coverage":coverage,"runs":jobs})
    return methods


def correlation_score(truth, prediction, identity):
    return score(truth,prediction,identity)[0]["rho"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--scope",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scheme",type=int,choices=(2,3),default=2)
    p.add_argument("--modality",choices=("met","multi"),default="met")
    p.add_argument("--config",default="metabolic-program-full")
    p.add_argument("--group",default="residual")
    p.add_argument("--partial",action="store_true")
    p.add_argument("--frozen",action="store_true")
    p.add_argument("--seed", type=int, action="append", help="Include only these training seeds")
    p.add_argument("--outer-fold", type=int, choices=range(3), action="append")
    p.add_argument("--confirmed-identity-audit", type=Path,
                   help="Score the independently defined confirmed-identity metabolite endpoint")
    p.add_argument("--peer-scheme", type=int, choices=(2,3),
                   help="Use the same available panel-folds as the other cross-fitting scheme")
    a=p.parse_args()
    if a.outer_fold and not a.partial:
        p.error("An explicit outer-fold subset requires --partial")
    values=collect(a.runs,a.scope,a.out,a.scheme,a.modality,a.config,a.group,
                   partial=a.partial,frozen=a.frozen,seeds=a.seed,outer_folds=a.outer_fold,
                   confirmed_audit=a.confirmed_identity_audit,peer_scheme=a.peer_scheme)
    print(json.dumps({k:v["model"]["metabolism"] for k,v in values.items()}))


if __name__=="__main__":
    main()
