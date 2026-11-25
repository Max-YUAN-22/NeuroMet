"""Run approved paper tasks with independent preparation, prediction and scoring stages."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_residual import choose_ridge, fit_anchor
from metacompass.metabolic_external_replay import unitedmet_call
from metacompass.metabolic_program_compare import checked_prediction, donor_draws, grade_panel, interval
from metacompass.metabolic_target_audit import donor_measurement
from metacompass.v71_data import json_write


def authorize(config, record, lane, study):
    if record is None:
        raise ValueError("This evaluation is locked pending the project's explicit final authorization")
    signed = json.loads(record.read_text())
    if (signed.get("frozen_config_sha256")!=file_digest(config) or
            [lane,study] not in signed.get("authorized_evaluations", ())):
        raise ValueError("Authorization does not match the frozen plan and named task")
    if not signed.get("project_authorization_ref"):
        raise ValueError("Record the project's final authorization reference")
    return signed


def exact_roles(train, control, query):
    a,b,c=(set(x) for x in (train,control,query))
    unresolved={k for k in (a|b|c) if str(k).strip().casefold() in {"","none","unknown","na","nan"}}
    if (a&b) or (a&c) or (b&c) or unresolved:
        raise ValueError("Donor roles overlap or have unresolved identifiers")


def verify_bundle(path, receipt, role):
    expected=receipt.get("input_sha256",{}).get(role)
    if not expected or file_digest(path)!=expected:
        raise ValueError(f"Input differs from the frozen {role} packet")


def packet(path, *, labelled):
    with np.load(path,allow_pickle=False) as f:
        requested={"x","genes","donor","sample","study","rna_units"}
        if labelled:
            requested|={"y","targets","assay_units"}
        if set(f.files)!=requested:
            raise ValueError("Unexpected RNA/label packet schema")
        d={k:f[k] for k in sorted(requested)}
    if (d["x"].shape!=(len(d["sample"]),len(d["genes"])) or
            len(set(d["sample"]))!=len(d["sample"]) or len(set(d["genes"]))!=len(d["genes"]) or
            not np.all([arr.ndim==1 and len(arr)==len(d["sample"]) for arr in (d["study"],d["donor"])])):
        raise ValueError("Packet sample or gene axes are inconsistent")
    if labelled and (d["y"].shape!=(len(d["sample"]),len(d["targets"])) or
                     len(set(d["targets"]))!=len(d["targets"])):
        raise ValueError("Label and chemistry axes are inconsistent")
    return d


def truth_packet(path):
    with np.load(path,allow_pickle=False) as f:
        fields={"sample","donor","study","targets","y","assay_units"}
        if set(f.files)!=fields:
            raise ValueError("Unexpected outcome packet schema")
        return {k:f[k] for k in fields}


def check_matching_prediction_axes(ref,q):
    if not (np.array_equal(ref["genes"],q["genes"]) and ref["rna_units"]==q["rna_units"]):
        raise ValueError("Input genes or RNA units differ")
    exact_roles(ref["donor"],[],q["donor"])
    if set(ref["sample"]) & set(q["sample"]):
        raise ValueError("A reference specimen also appears in query")


def ridge_rna_inputs(ref,q):
    check_matching_prediction_axes(ref,q)
    def transform_rna(pkt):
        if str(pkt["rna_units"])=="TPM":
            if np.any(pkt["x"] < 0):
                raise ValueError("Negative expression value in a TPM packet")
            return pkt|{"x":np.log1p(pkt["x"]),"rna_units":np.array("log1p(TPM)")}
        return pkt
    return transform_rna(ref),transform_rna(q)


def unitedmet_predict(ref,q,options):
    check_matching_prediction_axes(ref,q)
    refs=list(dict.fromkeys(ref["study"].tolist()))
    if len(refs)!=3 or len(set(q["study"]))!=1 or bool(set(refs)&set(q["study"])):
        raise ValueError("The paper rotation uses three reference studies and one distinct query study")
    if str(ref["rna_units"])!="TPM":
        raise ValueError("Native UnitedMet expects TPM")
    a=[ref["study"]==k for k in refs]
    nonzero=np.isfinite(ref["y"]).any(0)
    predictions,summary=unitedmet_call([*[ref["x"][i] for i in a],q["x"]],
        [*[ref["y"][i][:,nonzero] for i in a],np.full((len(q["sample"]),int(nonzero.sum())),np.nan)],
        options["latent_dimension"],options["max_steps"],options["posterior_draws"],options["seed"])
    out=np.full((len(q["sample"]),len(nonzero)),np.nan)
    out[:,nonzero]=predictions
    return out,summary


def ridge_predict(ref,q):
    check_matching_prediction_axes(ref,q)
    # Fold-fit rank transform and targets remain in the predeclared assay units.
    setting, fallback=choose_ridge(ref["x"],ref["y"],ref["donor"],False)
    z,norm=fit_anchor(ref["x"],q["x"],ref["y"],ref["donor"],setting,False)
    return z*norm[1]+norm[0],{"view":setting[0],"penalty":setting[1],"fallback":fallback}


def predict(args, receipt, spec):
    for p,n in ((args.query,"query_rna"),(args.model,"frozen_model" if args.lane=="true_external_transfer" else "reference_pairs")):
        verify_bundle(p,receipt,n)
    q=packet(args.query,labelled=False)
    if set(q["study"])!={args.study}:
        raise ValueError("Unexpected query study")
    predictions={}
    metadata={}
    if args.lane=="paper_native_retraining":
        ref=packet(args.model,labelled=True)
        units=str(ref["assay_units"])
        if args.study in spec["paper_native_retraining"]["unitedmet"]["outer_rotations"]:
            u=spec["paper_native_retraining"]["unitedmet"]
            if set(ref["study"])!=set(u["outer_rotations"][args.study]):
                raise ValueError("Paper-native rotation differs from the frozen author recipe")
            settings=u.get("frozen_rotation_settings",{}).get(args.study)
            if not settings:
                raise ValueError("Freeze this rotation's source-backed fit settings before predicting")
            predictions["unitedmet"],metadata["unitedmet"]=unitedmet_predict(ref,q,settings)
        ref_ridge,q_ridge=ridge_rna_inputs(ref,q)
        predictions["ridge"],metadata["ridge"]=ridge_predict(ref_ridge,q_ridge)
        if args.prior:
            from metacompass.metabolic_paper_gpr import native_prior
            verify_bundle(args.prior,receipt,"native_prior")
            predictions.update(native_prior(ref_ridge,q_ridge,args.prior))
        axis=ref["targets"]
    else:
        from metacompass.metabolic_paper_gpr import predict_frozen
        predictions,axis=predict_frozen(args.model,q)
        with np.load(args.model,allow_pickle=False) as f:
            units=str(f["assay_units"])
        for lane in predictions:
            metadata[lane]={"refit":False,"label_calibration":False}
    # Optional author forecasts are finalized before a truth packet can be accessed.
    if args.author:
        verify_bundle(args.author,receipt,"author_predictions")
        with np.load(args.author,allow_pickle=False) as f:
            if not (np.array_equal(f["sample"],q["sample"]) and np.array_equal(f["targets"],axis)):
                raise ValueError("Author predictions require the identical frozen query and target axes")
            for name in f.files:
                if name not in ("sample","targets") and name not in predictions:
                    if f[name].shape!=(len(q["sample"]),len(axis)):
                        raise ValueError("Author forecast dimensions differ")
                    predictions[name]=f[name]
                    metadata[name]={"origin":"authorized author prediction artifact"}
    np.savez_compressed(args.out/"predictions.npz", sample=q["sample"],donor=q["donor"],
                        study=q["study"],targets=axis,**predictions)
    json_write(args.out/"prediction-receipt.json",{"source_sha256":file_digest(Path(__file__)),
        "input_config_sha256":file_digest(args.config),"predictions_sha256":file_digest(args.out/"predictions.npz"),
        "study":args.study,"lane":args.lane,"assay_units":units,"methods":metadata})


def score(p,y,boot=2000,rank_only=True):
    if not all(np.array_equal(p[k],y[k]) for k in ("sample","donor","targets","study")):
        raise ValueError("Predictions and query truth use different observed coordinates")
    methods=[k for k in p if k not in ("sample","donor","targets","study")]
    if any(p[k].shape!=y["y"].shape for k in methods):
        raise ValueError("Prediction/label arrays have different dimensions")
    if "ridge" not in methods:
        raise ValueError("Use the Ridge prediction on the same support for paired inference")
    result={}
    for study in np.unique(p["study"]):
        layer=p["study"]==study
        valid=np.isfinite(y["y"][layer])
        for k in methods:
            valid &= np.isfinite(p[k][layer])
        label=np.where(valid,y["y"][layer],np.nan)
        d,z=donor_measurement(label,p["donor"][layer])
        available=np.isfinite(z).sum(0)>=8
        if not available.any():
            result[str(study)]={"donors":len(d),"targets":0}
            continue
        draws,_=donor_draws({str(study):d},{str(study):str(study)},boot,3019)
        predictions={}
        for k in methods:
            _,v=donor_measurement(np.where(valid,p[k][layer],np.nan),p["donor"][layer])
            predictions[k]=checked_prediction(donor=d,profile_row=np.arange(len(d)),target=np.arange(len(available)),
                               identity=np.repeat("frozen_target",len(available)),truth=z,
                               predicted=np.nan_to_num(v),supported=available)
        stats={}
        for method,candidate in predictions.items():
            g=grade_panel({3019:candidate},{3019:predictions["ridge"]},draws[str(study)],True)
            values=g["rho"]["left"][0]
            per_target=[]
            for idx,rho in zip(np.flatnonzero(available),values,strict=True):
                keep=np.isfinite(z[:,idx])
                a,b=z[keep,idx],candidate.predicted[keep,idx]
                r2=None if rank_only or method=="unitedmet" or np.ptp(a)==0 else float(1-np.sum((a-b)**2)/np.sum((a-a.mean())**2))
                pearson=None if np.ptp(a)==0 or np.ptp(b)==0 else float(pearsonr(a,b).statistic)
                per_target.append({"target":str(p["targets"][idx]),"spearman":float(rho),"r2":r2,"pearson":pearson,
                                   "observations":int(keep.sum())})
            stats[method]={"mean_spearman":float(values.mean()),"median_spearman":float(np.median(values)),
                           "paired_delta_mean":float((values-g["rho"]["right"][0]).mean()),
                           "paired_delta_median_spearman":float(np.median(values)-np.median(g["rho"]["right"][0])),
                           "paired_delta_mean_95":interval(g["delta_bootstrap"]),
                           "observations":g["observations"],"targets":g["q"],"per_target":per_target}
        result[str(study)]={"donors":len(d),"targets":int(available.sum()),"methods":stats}
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("preflight","predict","score"))
    a.add_argument("--lane",choices=("true_external_transfer","paper_native_retraining"),required=True)
    a.add_argument("--study",required=True)
    for name in ("config","authorization","query","model","prior","truth","out","author"):
        a.add_argument(f"--{name}",type=Path,required=name=="config")
    args=a.parse_args()
    spec=json.loads(args.config.read_text())
    if args.stage=="preflight":
        print(json.dumps({"lane":args.lane,"study":args.study,"plan_sha256":file_digest(args.config),
             "status":"protected and awaiting final authorization","target_values_read":0}))
        return
    if spec.get("phase")!="approved_frozen":
        a.error("The preflight plan is locked. Use the final approved and frozen evaluation plan.")
    receipt=authorize(args.config,args.authorization,args.lane,args.study)
    os.umask(0o077)
    if args.out is None:
        a.error("Supply --out for prediction and scoring")
    with threadpool_limits(4):
        if args.stage=="predict":
            if args.truth is not None or args.query is None or args.model is None:
                a.error("Prediction requires --query and --model and accepts no query truth path")
            args.out.mkdir(parents=True)
            predict(args,receipt,spec)
        else:
            if args.truth is None:
                a.error("Scoring requires the authorized --truth packet")
            seal=json.loads((args.out/"prediction-receipt.json").read_text())
            pred=args.out/"predictions.npz"
            if (seal["predictions_sha256"]!=file_digest(pred) or seal["input_config_sha256"]!=file_digest(args.config)
                    or seal["study"]!=args.study or seal["lane"]!=args.lane):
                raise ValueError("The prediction seal differs from this approved task")
            verify_bundle(args.truth,receipt,"query_truth")
            query=truth_packet(args.truth)
            rank_only=receipt.get("rank_only",True)
            if not rank_only and (str(query["assay_units"])!=seal["assay_units"] or
                                  seal["assay_units"]!=receipt.get("verified_common_assay_units")):
                raise ValueError("Absolute scoring requires preverified identical assay units")
            with np.load(pred,allow_pickle=False) as f:
                result=score(dict(f),query,spec["bootstrap_draws"],rank_only=rank_only)
            json_write(args.out/"scores.json",result)


if __name__=="__main__":
    main()
