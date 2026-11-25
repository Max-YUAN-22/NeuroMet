"""Nested readouts for frozen ProgramHub features and nonnegative kernel mixtures."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import load_panels, scale_targets, score
from metacompass.metabolic_formal_residual import grouped_splits, scale
from metacompass.v5_experiment import _source_weights
from metacompass.v6_baselines import features, kernel_predict, kernels, mask_groups
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation
from metacompass.v8_train import selection_scores
from metacompass.metabolic_program_compare import checked_prediction, donor_draws, grade_panel, interval, macro, study_groups
from metacompass.metabolic_program_data import nested_partition

PENALTIES = (.05, 1., 8.)
COEFFICIENTS = (0., .25, .5, 1., 2.)


def bank(x, q, deep, query, control, control_query):
    views = {}
    for name, fit, dev, view in (("raw", x,q,"log"),("rank",x,q,"rank"),
                                 ("deep",deep,query,"log"),("random",control,control_query,"log")):
        a,b,keep = features(fit,dev,view)
        if not len(keep):
            result = np.zeros((len(fit),len(fit))), np.zeros((len(dev),len(fit)))
        else:
            result = kernels(a,b,"linear")
        views[name] = result
        if name == "deep":
            views["deep_rbf"] = kernels(a,b,"rbf") if len(keep) else result
    return views


def solve(gram, cross, labels, donors, penalties=PENALTIES):
    supported = np.isfinite(labels).sum(0) >= 8
    return kernel_predict(gram,cross,labels,np.repeat("assay",len(labels)),donors,
                          supported,penalties,minimum=8)


def mix(a, b, strength):
    if strength < 0:
        raise ValueError("Kernel weights must be nonnegative")
    return tuple(x + strength*y for x,y in zip(a,b,strict=True))


def rules_for(views):
    for kind in ("raw","rank","deep","random","deep_rbf"):
        yield kind,0.,views[kind]
    for k in COEFFICIENTS:
        yield "raw_deep",k,mix(views["raw"],views["deep"],k)


def objective(pred, truth):
    obs = np.isfinite(pred) & np.isfinite(truth)
    if not obs.any():
        return None
    return float(np.mean((pred[obs]-truth[obs])**2))


def marginal_objective(raw, extra, y, donors, alpha, weight):
    """Restricted marginal likelihood on fitting rows with target-wise intercepts."""
    if weight < 0:
        raise ValueError("Kernel weights must be nonnegative")
    total = 0.
    endpoints = 0
    for rows, cols in mask_groups(y, np.isfinite(y).sum(0)>=8,8):
        gram = (raw+weight*extra)[np.ix_(rows,rows)].copy()
        w = _source_weights(np.repeat("assay",len(rows)),donors[rows])
        gram.flat[::len(rows)+1] += alpha/w
        chol, low = cho_factor(gram,lower=True,check_finite=False)
        obs = y[np.ix_(rows,cols)]
        z = cho_solve((chol,low),np.column_stack((obs,np.ones(len(obs)))),check_finite=False)
        intercept = z[:,:-1].sum(0) / z[:,-1].sum()
        residual = obs-intercept
        quadratic = (residual*(z[:,:-1]-z[:,-1,None]*intercept)).sum(0)
        log_det = 2*np.log(chol.diagonal()).sum()+np.log(z[:,-1].sum())
        total += (quadratic.sum()+len(cols)*log_det)/len(rows)
        endpoints += len(cols)
    return float(total/max(1,endpoints)+.02*weight**2)


def choose(scores, fallback=None):
    values = [(np.mean(x), -key[1], key) for key,x in scores.items() if len(x) == 3]
    return max(values)[-1] if values else fallback


def fit_panel(raw_x, test_x, y, donors, deep, test_deep, random, test_random, identity, inherited):
    folds = []
    metrics = {}
    for fit, val in grouped_splits(donors,"round2-kernel-selection",count=3):
        matrices = bank(raw_x[fit],raw_x[val],deep[fit],deep[val],random[fit],random[val])
        train,validation = scale_targets(y[fit],y[val],inherited)
        d = donors[fit]
        folds.append((matrices,train,validation,d))
        for name,weight,gram in rules_for(matrices):
            for alpha,p in solve(*gram,train,d).items():
                for subgroup, mask in (("all",np.ones(y.shape[1],bool)),
                                        ("known",identity=="reliable_compound_or_lipid_identity"),
                                        ("other",identity!="reliable_compound_or_lipid_identity")):
                    key = (subgroup,name,weight,alpha)
                    rho = correlation(validation[:,mask],p[:,mask],minimum=4)["rho"]
                    if rho is not None:
                        metrics.setdefault(key,[]).append(rho)
    selected = {}
    for key in ("raw","rank","deep","random","deep_rbf","raw_deep"):
        options = {(k[3],k[2]):v for k,v in metrics.items() if k[:2] == ("all",key)}
        selected[key] = choose(options,(1.,0.))
    best_raw = max(("raw","rank"),key=lambda k: np.mean(metrics.get(
                  ("all",k,0.,selected[k][0]),[-np.inf])))
    alpha=selected["raw"][0]
    total = bank(raw_x,test_x,deep,test_deep,random,test_random)
    support,_ = scale_targets(y,y[:0],inherited)
    forecasts = {key: solve(*total[key],support,donors,(reg[0],))[reg[0]]
                 for key,reg in selected.items() if key != "raw_deep"}
    forecasts["calibration_raw_ridge"] = forecasts[best_raw]
    forecasts["raw_deep"] = solve(*mix(total["raw"],total["deep"],selected["raw_deep"][1]),
                                 support,donors,(selected["raw_deep"][0],))[selected["raw_deep"][0]]
    conditioned = forecasts["raw_deep"].copy()
    for group,keep in (("known",identity=="reliable_compound_or_lipid_identity"),
                       ("other",identity!="reliable_compound_or_lipid_identity")):
        # Sparse descriptor strata fall back to the shared coefficient.
        candidate = {(k[3],k[2]):v for k,v in metrics.items() if k[:2]==(group,"raw_deep") and len(v)==3}
        group_choice = choose(candidate,selected["raw_deep"]) if keep.sum()>=12 else selected["raw_deep"]
        w = .5*(group_choice[1]+selected["raw_deep"][1])
        lam = selected["raw_deep"][0]
        conditioned[:,keep] = solve(*mix(total["raw"],total["deep"],w),support[:,keep],donors,(lam,))[lam]
        selected[f"descriptor_{group}"] = lam,w
    forecasts["descriptor_mixture"] = conditioned
    # Episodic support/query loss learns one projected scalar; the raw kernel
    # is held at one and the Ridge penalty is locked for this comparison.
    def episode_loss(weight):
        losses=[]
        for views,t,v,d in folds:
            p=solve(*mix(views["raw"],views["deep"],weight),t,d,(alpha,))[alpha]
            loss=objective(p,v)
            if loss is not None:
                losses.append(loss)
        return float(np.mean(losses)+.02*weight**2) if losses else 1e4+.02*weight**2
    fit=minimize_scalar(episode_loss,bounds=(0.,2.),method="bounded",options={"maxiter":10,"xatol":.03})
    _, episodic=min((episode_loss(w),w) for w in (0.,float(fit.x),2.))
    forecasts["episodic_mixture"]=solve(*mix(total["raw"],total["deep"],episodic),
                                       support,donors,(alpha,))[alpha]
    selected["episodic_mixture"] = alpha,episodic
    # Same input kernels, fixed lambda and coefficient penalty, but fit the
    # coefficient using train marginal likelihood without query episodes.
    fit_only = lambda w: marginal_objective(total["raw"][0],total["deep"][0],support,donors,alpha,w)
    solution = minimize_scalar(fit_only,bounds=(0.,2.),method="bounded",
                               options={"maxiter":10,"xatol":.03})
    _, marginal = min((fit_only(w),w) for w in (0.,float(solution.x),2.))
    forecasts["marginal_mixture"] = solve(*mix(total["raw"],total["deep"],marginal),
                                          support,donors,(alpha,))[alpha]
    selected["marginal_mixture"] = alpha,marginal
    center, spread = scale(y,inherited)
    forecasts = {key: value*spread+center for key,value in forecasts.items()}
    # Similarity of the two feature kernels after centering on calibration donors.
    aa,bb = (total[k][0] for k in ("raw","deep"))
    index=np.triu_indices(len(aa),1)
    similarity=np.corrcoef(aa[index],bb[index])[0,1] if len(index[0])>2 and np.ptp(aa[index]) and np.ptp(bb[index]) else None
    return forecasts, selected, {"off_diagonal_gram_correlation":similarity,
                                "inner_rhos":{"/".join(map(str,k)):v for k,v in metrics.items()}}


def run(release, directory, *, historical=False):
    os.umask(0o077)
    manifest=json.loads((release/"prepared/manifest.json").read_text())
    x=np.load(release/"prepared/bulk.npy",mmap_mode="r")
    with np.load(release/"prepared/split.npz",allow_pickle=False) as d:
        donors,held=d["donor"],d["held"]
    from metacompass.v8_optimization import internal_donor_mask
    allowed=~(held|internal_donor_mask(donors,held))
    query_allowed=(~held) if historical else allowed
    configurations={}
    for feat in sorted(directory.glob("*.features.npz")):
        panel=feat.name.removesuffix(".features.npz")
        inherited=panel in manifest["sources"]
        path=release/("prepared" if inherited else "assays")/f"{panel}.npz"
        with np.load(path,allow_pickle=False) as a:
            rows, raw=a["rows"],a["targets"]
        with np.load(feat,allow_pickle=False) as f:
            ca, qu=f["calibration_rows"],f["query_rows"]
            hidden,test_h,rand,test_r=(f[k] for k in ("calibration","query","random_calibration","random_query"))
        with np.load(directory/f"{panel}.npz",allow_pickle=False) as prediction:
            arrays={key:prediction[key] for key in ("targets","identity","truth","donor","rows")}
        if len(set(donors[ca])) < 6:
            continue
        if not allowed[ca].all() or not query_allowed[qu].all() or set(donors[ca]) & set(donors[qu]):
            raise ValueError(f"Forbidden donor in frozen feature views for {panel}")
        if not np.array_equal(arrays["rows"],qu):
            raise ValueError("Feature/prediction query rows differ")
        lookup={int(r):i for i,r in enumerate(rows)}
        training=raw[np.ix_([lookup[int(r)] for r in ca],arrays["targets"])]
        with threadpool_limits(4):
            p,params,details=fit_panel(x[ca],x[qu],training,donors[ca],hidden,test_h,rand,test_r,
                                       arrays["identity"],inherited)
        # Scores compare rank on the same assay rows. Do not combine coefficients
        # or feature vectors across separately trained encoders.
        np.savez_compressed(directory/f"{panel}.frozen.npz",**arrays,**p)
        configurations[panel]={"calibration_donors":len(set(donors[ca])),
                               "feature_sha256":file_digest(feat),
                               "kernel_selection":params,**details}
    json_write(directory/"frozen-kernels.json",{"source_sha256":file_digest(Path(__file__)),
               "protocol":"calibration-only grouped nested fit, matched rows and masks",
               "panels":configurations})


def bulkformer_replay_inputs(release, scope, frozen, *, fitting_panel=None):
    """Bind the archived BulkFormer view to the fixed original fitting folds."""
    from metacompass.metabolic_bulkformer_cache import KIND

    contract=json.loads((scope/"contract.json").read_text())
    strata=json.loads((scope/"target_strata.json").read_text())
    release_receipt=json.loads((frozen/"completed.json").read_text())
    h=np.load(frozen/"pooled.npy",mmap_mode="r")
    rows=np.load(frozen/"rows.npy")
    if (h.ndim != 2 or rows.ndim != 1 or len(h) != len(rows)
            or rows.dtype.kind not in "iu" or np.any(rows[1:] <= rows[:-1])
            or release_receipt["feature_sha256"] != file_digest(frozen/"pooled.npy")):
        raise ValueError("Frozen embedding receipt or alignment differs")
    with np.load(release/"prepared/split.npz",allow_pickle=False) as d:
        all_donors, held=d["donor"],d["held"]
    from metacompass.v8_optimization import internal_donor_mask
    all_fit=~(held|internal_donor_mask(all_donors,held))
    if release_receipt.get("kind") == KIND:
        from metacompass.v8_upstream import CHECKPOINT, WEIGHTS

        for key, path in (("scope_sha256", scope / "contract.json"),
                          ("prepared_manifest_sha256", release / "prepared/manifest.json"),
                          ("donor_split_sha256", release / "prepared/split.npz"),
                          ("rows_sha256", frozen / "rows.npy")):
            if release_receipt[key] != file_digest(path):
                raise ValueError(f"Regenerated BulkFormer cache differs for {key}")
        upstream = release_receipt["upstream"]
        if (release_receipt["weight_sha256"] != WEIGHTS or upstream["checkpoint"] != CHECKPOINT
                or upstream["trainable_parameters"] or release_receipt["pooling"] != "mean-observed-v1"):
            raise ValueError("Regenerated cache does not use the pinned frozen BulkFormer model")
        if (not len(rows) or rows[0] < 0 or rows[-1] >= len(all_fit) or not all_fit[rows].all()
                or h.shape != (release_receipt["profiles"], release_receipt["width"]) or h.dtype != np.float32
                or not np.isfinite(h).all()):
            raise ValueError("Regenerated BulkFormer cache contains invalid fitting rows")
    outer_masks = np.stack([nested_partition(all_donors, all_fit, k, 2, 0, 3019)[1] for k in range(3)])

    def fitting_panels():
        selection = contract
        if fitting_panel is not None:
            if fitting_panel not in contract["metabolism_development_panels"]:
                raise ValueError(f"Panel outside the frozen scope: {fitting_panel}")
            selection = {**contract, "metabolism_development_panels": [fitting_panel]}
        for panel, _ in load_panels(release, selection, strata, contract["evaluation_seed"],
                                    contract["evaluation_targets"], fitting_only=True):
            index = np.searchsorted(rows, panel.fit_rows)
            if np.any(index == len(rows)) or not np.array_equal(rows[index], panel.fit_rows):
                raise ValueError("Frozen cache missing fitting profiles")
            membership = outer_masks[:, panel.fit_rows]
            if np.any(membership.sum(0) != 1):
                raise ValueError(f"Non-fitting profile or ambiguous outer fold in {panel.name}")
            folds = membership.argmax(axis=0)
            yield panel, np.asarray(h[index]), folds

    return contract, release_receipt, fitting_panels()


def existing_probe(release, scope, frozen, out):
    """Reevaluate the external frozen BulkFormer view inside original fitting donors."""
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True)
    contract, release_receipt, panels = bulkformer_replay_inputs(release, scope, frozen)
    scores, details, prediction_cache = {}, {}, {}
    for p, deep, folds in panels:
        rng=np.random.default_rng(3019)
        control_projection=rng.normal(size=(p.x_fit.shape[1],min(128,deep.shape[1]))).astype(np.float32)
        control=np.nan_to_num(p.x_fit) @ control_projection
        outputs={}
        details[p.name]={}
        for k in range(3):
            query=folds == k
            incoming=~query
            results,params,info=fit_panel(p.x_fit[incoming],p.x_fit[query],p.y_fit[incoming],p.fit_donors[incoming],
                                          deep[incoming],deep[query],control[incoming],control[query],p.identity,
                                          p.inherited_transform)
            for method,value in results.items():
                outputs.setdefault(method,np.full(p.y_fit.shape,np.nan,dtype=np.float32))[query]=value
            details[p.name][str(k)]={"weights":params,"fit_donors":int(len(set(p.fit_donors[incoming]))),
                                     "query_donors":int(len(set(p.fit_donors[query]))),**info}
        np.savez_compressed(out/f"{p.name}.npz",truth=p.y_fit,donor=p.fit_donors,identity=p.identity,**outputs)
        support=(np.isfinite(p.y_fit).sum(0)>=8)
        for values in outputs.values():
            support&=np.isfinite(values).all(0)
        scores[p.name]={name:score(p.y_fit[:,support],v[:,support],p.identity[support])[0]
                        for name,v in outputs.items()}
        prediction_cache[p.name]={name:checked_prediction(
            donor=p.fit_donors,profile_row=p.fit_rows,target=p.targets,identity=p.identity,truth=p.y_fit,
            predicted=values,supported=support) for name,values in outputs.items()}
        print(p.name,scores[p.name]["calibration_raw_ridge"]["rho"],flush=True)
    groups=study_groups(contract,list(scores))
    draws,sizes=donor_draws({name:next(iter(v.values())).donor for name,v in prediction_cache.items()},groups,2000,3019)
    report={}
    for method in next(iter(scores.values())):
        metrics=defaultdict(list)
        for name, q in scores.items():
            value=q[method]["rho"]
            if value is not None:
                metrics[contract["task_by_panel"][name]].append(value)
        bootstrap={}
        for name, versions in prediction_cache.items():
            detail=grade_panel({3019:versions[method]},{3019:versions["calibration_raw_ridge"]},draws[name],True)
            bootstrap[name]=None if detail is None else detail["delta_bootstrap"]
        report[method]=selection_scores({k:float(np.mean(v)) for k,v in metrics.items()})
        report[method]["delta_ci95"]={k:interval(v) for k,v in macro(bootstrap,list(scores),
            contract["task_by_panel"],contract["selection_weights"]).items()}
        for study in (*sizes, "leave_SKCM_out"):
            selected_panels=[p for p in scores if (groups[p]!="CPTAC-SKCM" if study=="leave_SKCM_out"
                                                   else groups[p]==study)]
            report[method].setdefault("study_summary",{})[study]=macro(
                {p:scores[p][method]["rho"] for p in scores},selected_panels,
                contract["task_by_panel"],contract["selection_weights"])
    direct_delta={}
    for name, versions in prediction_cache.items():
        detail=grade_panel({3019:versions["episodic_mixture"]},{3019:versions["raw"]},draws[name],True)
        direct_delta[name]=None if detail is None else detail["delta_bootstrap"]
    raw_matched={k:interval(v) for k,v in macro(direct_delta,list(scores),
                                                  contract["task_by_panel"],contract["selection_weights"]).items()}
    json_write(out/"nested-bulkformer.json",{"models":report,"panels":scores,"kernel_cv":details,"bootstrap_donors":sizes,
              "episodic_vs_same_penalty_raw":{"ci95":raw_matched,
                "delta_m":report["episodic_mixture"]["metabolism"]-report["raw"]["metabolism"]},
              "scope_sha256":file_digest(scope/"contract.json"),"frozen_sources":release_receipt,
              "source_sha256":file_digest(Path(__file__))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("directories",type=Path,nargs="*")
    parser.add_argument("--existing-bulkformer",type=Path)
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.existing_bulkformer:
        if args.scope is None or args.out is None:
            parser.error("BulkFormer probe requires --scope and --out")
        with threadpool_limits(4):
            existing_probe(args.release,args.scope,args.existing_bulkformer,args.out)
    for path in args.directories:
        run(args.release,path)


if __name__=="__main__":
    main()
