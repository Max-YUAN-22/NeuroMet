"""Check archived OOF outputs without rewriting or retuning the course benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from course_benchmark.inputs import HEADS, NEURAL, check_axes, internal, read_npz
from course_benchmark.run import write_table
from metacompass.metabolic_published_protocol import protocol

MODELS = ("ProgramHub Direct", "ProgramHub Multi-task", "OmniPLE")
REFERENCE = "Ridge"


def correlations(y, z, valid):
    def norm(a):
        mean = np.where(valid, a, 0.).sum(0) / valid.sum(0).clip(1)
        centered = np.where(valid, a - mean, 0.)
        return centered / np.linalg.norm(centered, axis=0).clip(1e-30)
    pearson = (norm(y)*norm(z)).sum(0)
    a, b = (rankdata(np.where(valid, v, np.nan), axis=0, nan_policy="omit") for v in (y,z))
    spearman = (norm(a)*norm(b)).sum(0)
    return pearson, spearman


def describe(y, predictions, donors, fields, targets, *, min_units=8):
    """Use the same measured cells for every prediction in the scope."""
    arrays = [y,*predictions.values()]
    mask = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    active = mask.sum(0)>=min_units
    for j in np.flatnonzero(active):
        if np.ptp(y[mask[:,j],j])==0 or len(set(donors[mask[:,j]]))<min_units:
            active[j] = False
    if not active.any():
        return []
    result = []
    truth, valid = y[:,active], mask[:,active]
    for name, values in predictions.items():
        z = values[:,active]
        p, s = correlations(truth,z,valid)
        for i, target in enumerate(targets[active]):
            mask_i = valid[:,i]
            a, b = truth[mask_i,i], z[mask_i,i]
            error = np.abs(a-b)
            sd, zs = float(np.std(a)), float(np.std(b))
            result.append({**fields, "target":str(target),"method":name,"observations":len(a),
                           "distinct_donors":len(set(donors[mask_i])), "spearman":s[i],"pearson":p[i],
                           "negative_forecast_spearman":-s[i], "prediction_mean":float(b.mean()),
                           "prediction_sd":zs, "prediction_iqr":float(np.subtract(*np.quantile(b,[.75,.25]))),
                           "outcome_sd":sd,"sd_ratio":zs/sd,"constant":bool(np.ptp(b)==0),
                           "near_constant":zs/sd < .05,
                           "huber":float(np.where(error<1,.5*error**2,error-.5).mean())})
    return result


def audit(root, release, scope, out):
    panels, _ = internal(release,scope,root)
    _, frozen, folds = protocol(release,scope)
    audit_rows, scores = [], []
    for full,p in zip(panels,frozen,strict=True):
        which = np.stack([f[p.fit_rows] for f in folds]).argmax(0)
        fields = {"panel":full.name,"study":full.study,"task":full.task,"units":"released assay"}
        pred = {m:full.predictions[m] for m in (REFERENCE,*MODELS)}
        rows = describe(p.y_fit,pred,p.fit_donors,fields | {"scope":"pooled_oof"},p.targets)
        for row in rows:
            row.pop("huber")  # Assay units differ, so pooled diagnostic loss is not reported.
        scores.extend(rows)
        for i in range(3):
            held = which==i
            within = describe(p.y_fit[held],{m:v[held] for m,v in pred.items()},
                              p.fit_donors[held],fields | {"scope":f"oof_fold_{i}"},p.targets)
            for row in within:
                row.pop("huber")
            scores.extend(within)
            for method in MODELS:
                folder,regime,_,_ = NEURAL[method]
                for arm in range(2):
                    run = root/folder/f"{i}:2:3019:3019:{regime}:metabolic-program-full"/str(arm)
                    data = read_npz(run/"residual"/f"{p.name}.npz")
                    check_axes(data,rows=p.fit_rows[held],donor=p.fit_donors[held],targets=p.targets)
                    valid = np.isfinite(p.y_fit[held])
                    assert np.array_equal(valid,np.isfinite(data["truth"]))
                    assert np.isfinite(data["absolute"]).all()
                    record = {"fold":i,"arm":arm,"method":method,"panel":p.name,
                              "rows":int(held.sum()),"targets":len(p.targets),"finite_labels":int(valid.sum()),
                              "changed_truth_values":int((valid & ~np.isclose(data["truth"],p.y_fit[held],
                                                                               rtol=2e-7,atol=1e-7)).sum())}
                    error = np.abs(data["ridge"]-pred[REFERENCE][held])
                    record["max_raw_ridge_difference"] = float(np.nanmax(error))
                    record["max_relative_ridge_difference"] = float(np.nanmax(error/np.maximum(1.,np.abs(pred[REFERENCE][held]))))
                    if folder==HEADS:
                        logs=json.loads((run/"residual/residual.json").read_text())
                        task="abundance" if full.task=="metabolite" else "lipid"
                        step,eta,_=logs["calibration_stats"]["family"]["inner_choices"][task]
                        np.testing.assert_array_equal(data["family_fixed"],data["family_step800"])
                        expected=data["ridge"]+eta*(data[f"family_step{step}"]-data["ridge"])
                        np.testing.assert_allclose(data["family_selected_family"],expected,rtol=3e-6,atol=3e-5)
                        record.update(family_step=int(step),family_eta=float(eta))
                    audit_rows.append(record)
    write_table(out/"alignment.tsv",audit_rows)
    write_table(out/"oof_targets.tsv.gz",scores)


def parser(description):
    p=argparse.ArgumentParser(description=description)
    for name in ("release","scope","archive","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    return p


if __name__=="__main__":
    args=parser(__doc__).parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(4):
        audit(args.archive,args.release,args.scope,args.out)
