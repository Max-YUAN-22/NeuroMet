"""Evaluate development-locked v3 forecasts only after computing every outer prediction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file
from metacompass.metabolite_benchmark import STUDIES, rank_skill, ridge, scored
from metacompass.v3_adaptation import Fold, mixed_kernel, neural
from metacompass.v3_pretraining import MODES
from metacompass.v3_refinement import centered_kernel


def reference(base,fold,held,choices):
    pathway=ridge(*fold.pathway,fold.relative,choices[held]["settings"]["pathway"])
    result=fold.base.copy()
    result[:,fold.support]=pathway
    path=base/"transductive"/f"{held}.local.npz"
    with np.load(path) as source:
        un=source["unitedmet"]
    if un.shape!=fold.base.shape or not np.isfinite(un).all():
        raise ValueError(f"Invalid PR #17 UnitedMet prediction axis for {held}")
    return result,un


def evaluate(data,bank,registry,cfg,args):
    output=args.output
    output.mkdir(parents=True,exist_ok=False)
    proof=json.loads((args.selection/"run.json").read_text())
    config_hash=file_digest(args.config)
    if proof["training_rna_sha256"]!=bank.rna_hash or proof["graph_sha256"]!=bank.graph_hash:
        raise ValueError("The locked development graph or pretraining data changed")
    if proof["source_inventory_sha256"]!=file_digest(data.path/"inventory.json") or proof["config_sha256"]!=config_hash:
        raise ValueError("The locked development target data or settings changed")
    historical=Path("artifacts/metabolic-v3")
    choices={r["held_study"]:r for r in json.loads((historical/"inductive/locks.json").read_text())}
    locks=json.loads((args.selection/"selection.json").read_text())
    if [r["held"] for r in locks]!=list(STUDIES):
        raise ValueError("Every outer fold must be locked before scoring")
    refinements=[]
    optional=((args.refinement,args.refinement_config),(args.local_selection,args.local_config),
              (args.decoder_selection,args.decoder_config))
    for folder, config in optional:
        if not folder:
            continue
        identity=json.loads((folder/"run.json").read_text())
        if (identity["graph_sha256"]!=bank.graph_hash or identity["pretraining_rna_sha256"]!=bank.rna_hash
                or identity["config_sha256"]!=file_digest(config)
                or identity["source_inventory_sha256"]!=proof["source_inventory_sha256"]
                or identity["checkpoints"]!=proof["checkpoint_sha256"]):
            raise ValueError("Development refinement inputs changed")
        options={r["held"]:r["models"] for r in json.loads((folder/"selection.json").read_text())}
        if list(options)!=list(STUDIES):
            raise ValueError("Development refinement did not lock all folds")
        refinements.append(options)
    for mode in MODES:
        for seed in cfg["seeds"]:
            bank.checkpoint(mode,seed)
    if any(bank.checksums.get(k)!=v for k,v in proof["checkpoint_sha256"].items()):
        raise ValueError("A development checkpoint changed")
    caches, checks, final_curves, evaluation_plans = {}, {}, [], []
    for record in locks:
        held=record["held"]
        fold=Fold(data,[c for c in STUDIES if c!=held],[held],registry)
        fc=record["models"]
        model_plans={}
        refined=[item[held] for item in refinements]
        common=max([fc["real"]["nonzero_transfer"]]+[r["real"] for r in refined],
                   key=lambda row:row["selection"])
        centered=next((r["rna"] for r in refined if "rna" in r),None)
        if centered is not None:
            model_plans["study_centered_ridge"]=(centered,[cfg["seed"]])
        for mode in MODES:
            primary=max([fc[mode]["primary"]]+[r[mode] for r in refined],
                        key=lambda row:row["selection"])
            model_plans[f"selected_{mode}"]=(primary,cfg["seeds"])
            model_plans[f"matched_{mode}"]=({**common,"mode":mode},cfg["seeds"])
            direct=max([fc[mode]["standalone"]]+[r[mode]["standalone"] for r in refined if "standalone" in r[mode]],
                       key=lambda p:p["selection"])
            model_plans[f"direct_{mode}"]=(direct,cfg["seeds"])
        for candidate,setting in fc["real"]["per_regime"].items():
            if candidate!="direct":
                model_plans[f"regime_{candidate}"]=(setting,[cfg["seed"]])
        plan={"held":held,"comparisons":model_plans,"fixed_pr17_pathway":choices[held]["settings"]["pathway"],
              "strength_ridge":record["ridge_strength"],"n_reference":len(fold.fit),"n_held":len(fold.query),
              "support_assays":int(fold.support.sum())}
        evaluation_plans.append(plan)
        json_file(output/"evaluation_lock.json",evaluation_plans)

        baseline=fold.anchor(record["ridge_strength"])
        pathway,un=reference(historical,fold,held,choices)
        with np.load(historical/"inductive"/f"{held}.local.npz") as original:
            if not np.allclose(original["ridge"],baseline,atol=2e-5,rtol=1e-5):
                raise ValueError(f"Ridge replay differs for {held}")
        predictions={"ridge":baseline,"pathway":pathway,"unitedmet_transductive":un}
        per_seed={}
        trial_cache={}
        weight_dir=output/f"heads/{held}"
        weight_dir.mkdir(parents=True)
        for method,(plan,seeds) in model_plans.items():
            results=[]
            for seed in seeds:
                mode,var,alpha,w,epochs=(plan[n] for n in ("mode","variant","anchor","weight","epochs"))
                if var=="kernel":
                    p=mixed_kernel(fold,bank,mode,seed,w)
                elif var in {"centered_kernel","local_prior_kernel"}:
                    p=centered_kernel(fold,bank,mode,seed,w,alpha,local_prior=var=="local_prior_kernel")
                elif w==0:
                    p=fold.anchor(alpha)
                else:
                    key=(mode,seed,var,epochs)
                    if key not in trial_cache:
                        path=weight_dir/f"{mode}-{seed}-{var}-{epochs}.pt"
                        delta,_,curve=neural(fold,bank,mode,seed,var,cfg,fold.anchor(16.),budget=epochs,keep=path)
                        checks[str(path.relative_to(output))]=file_digest(path)
                        final_curves.extend({"held":held,"mode":mode,"seed":seed,"variant":var,**item} for item in curve)
                        trial_cache[key]=delta
                    anchor=fold.anchor(alpha) if alpha else fold.base
                    p=anchor+w*trial_cache[key]
                results.append(p)
                per_seed[method,seed]=p
            predictions[method]=np.mean(results,axis=0)
        file=output/f"{held}.local.npz"
        np.savez_compressed(file,**predictions,
                           **{method+"__"+str(seed):p for (method,seed),p in per_seed.items()})
        checks[file.name]=file_digest(file)
        caches[held]=(fold.support,predictions,per_seed)
        print("Forecasts persisted",held,flush=True)
        if final_curves:
            pd.DataFrame(final_curves).to_csv(output/"refit_learning.csv",index=False)
    # All forecasts across all four studies are read-only from this point onwards.
    json_file(output/"forecast_hashes.json",checks)

    metrics,details,individual,contrasts=[],[],[],[]
    boot={}
    mapped=np.asarray([row["status"].startswith("matched")
                       for row in json.loads((data.path/"metabolite_registry.json").read_text())])
    for held,(support,predictions,per_seed) in caches.items():
        truth=data.measured(held)
        by_method={}
        for method,pred in predictions.items():
            lane="target_RNA_transductive" if method=="unitedmet_transductive" else "inductive"
            frame=scored(truth,pred,support,data,held,method,lane)
            frame["mapped_human_gem"]=mapped
            details.append(frame)
            by_method[method]=frame.spearman.to_numpy()
        ref=by_method["ridge"]
        for method,scores in by_method.items():
            valid=np.isfinite(scores)
            ms=scores[mapped&valid]
            metrics.append({"held":held,"method":method,"spearman":float(np.nanmedian(scores)),
                            "scored":int(valid.sum()),"mapped_scored":len(ms),"mapped_median":float(np.median(ms)),
                            "fraction_above_ridge":float(np.mean(scores[valid]>ref[valid]))})
        for (method,seed),p in per_seed.items():
            r=rank_skill(truth[:,support],p[:,support])
            individual.append({"held":held,"method":method,"seed":seed,"median_spearman":float(np.nanmedian(r))})
        rng=np.random.default_rng(cfg["seed"]+STUDIES.index(held))
        observed=np.isfinite(ref)
        y=truth[:,observed]
        rows=rng.integers(0,len(y),size=(cfg["bootstrap_replicates"],len(y)))
        boot[held]={method:np.asarray([np.nanmedian(rank_skill(y[ix],pred[ix][:,observed])) for ix in rows])
                    for method,pred in predictions.items()}
    points=pd.DataFrame(metrics)
    for method,rows in points.groupby("method"):
        for comparator in ("ridge","matched_randomized","matched_generic"):
            if method==comparator or method=="unitedmet_transductive":
                continue
            base=points[points.method.eq(comparator)].set_index("held")
            data_=rows.set_index("held")
            arrays=[]
            for held in STUDIES:
                draws=boot[held][method]-boot[held][comparator]
                arrays.append(draws)
                lo,hi=np.quantile(draws,[.025,.975])
                contrasts.append({"held":held,"method":method,"reference":comparator,
                                  "delta":data_.loc[held,"spearman"]-base.loc[held,"spearman"],
                                  "ci_low":lo,"ci_high":hi})
            lo,hi=np.quantile(np.mean(arrays,axis=0),[.025,.975])
            contrasts.append({"held":"mean","method":method,"reference":comparator,
                              "delta":float(data_.spearman.mean()-base.spearman.mean()),"ci_low":lo,"ci_high":hi})
    points.to_csv(output/"study_summary.csv",index=False)
    (points.groupby("method")[["spearman","mapped_median","fraction_above_ridge"]]
     .mean().sort_values("spearman",ascending=False).to_csv(output/"macro.csv"))
    pd.DataFrame(individual).to_csv(output/"seeds.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(output/"per_metabolite.csv",index=False)
    pd.DataFrame(contrasts).to_csv(output/"paired.csv",index=False)
    json_file(output/"run.json",{"config_sha256":config_hash,"development_lock_sha256":file_digest(args.selection/"selection.json"),
                            "refinement_locks":{f.name:file_digest(f/"selection.json") for f,_ in optional if f},
              "evaluation_lock_sha256":file_digest(output/"evaluation_lock.json"),"device":bank.device,
              "checkpoint_sha256":bank.checksums,"forecast_and_head_manifest_sha256":file_digest(output/"forecast_hashes.json")})


def reserve(data_path, output):
    """Create independent extension split manifests with no label reads."""
    output.mkdir(parents=True,exist_ok=False)
    campus=data_path/"converted_extensions/camp_atlas"
    dataset=[]
    for path in sorted(campus.glob("*/sample_registry.local.csv")):
        dataset.append(pd.read_csv(path))
    camp=pd.concat(dataset,ignore_index=True)
    seen=camp["unitedmet_overlap"]
    external=camp.study.eq("GBM")
    if (seen&external).any() or camp[external].sample_id.duplicated().any():
        raise ValueError("Reserved brain cancer cohort overlaps UnitedMet")
    camp["role"]=np.select([seen,external,camp.tissue.ne("Tumor")],
                           ["exclude_unitedmet","untouched_held","exclude_non_tumor"],default="candidate_development")
    cc=pd.read_csv(data_path/"converted_extensions/ccle/sample_registry.local.csv")
    held=set(cc.loc[cc.lineage.eq("Lung"),"case"])
    if not held or cc.case.isna().any():
        raise ValueError("A CCLE donor identity or holdout is missing")
    cc["role"]=np.where(cc.lineage.eq("Lung"),"untouched_held",
                       np.where(cc.case.isin(held),"exclude_cross_lineage_donor","candidate_development"))
    camp_path=output/"camp_split.local.csv"
    cc_path=output/"ccle_split.local.csv"
    camp[["sample_id","study","role","rna_unit"]].to_csv(camp_path,index=False)
    cc[["sample_id","case","lineage","role"]].to_csv(cc_path,index=False)
    json_file(output/"reserve.json",{"CAMP":camp.role.value_counts().to_dict(),
                              "CCLE":cc.role.value_counts().to_dict(),
                              "CCLE_held_donors":len(held),"CAMP_held_study":"GBM","CCLE_held_lineage":"Lung",
                              "CAMP_split_sha256":file_digest(camp_path),"CCLE_split_sha256":file_digest(cc_path),
                              "unresolved":"CAMP donor aliases are incomplete. Registry identities and pretraining exclusions are verified; independent donor linkage remains to be audited."})
