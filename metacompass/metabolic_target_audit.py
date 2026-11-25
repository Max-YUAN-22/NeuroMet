"""Audit frozen direct-metabolomics targets and test one constrained local kernel."""
import argparse
from collections import defaultdict
from dataclasses import replace
import itertools
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import load_panels
from metacompass.metabolic_formal_residual import choose_ridge, grouped_splits, scale, transform
from metacompass.metabolic_program_data import assay_annotations, nested_partition
from metacompass.metabolic_program_compare import checked_prediction, donor_draws, grade_panel, interval, macro, study_groups
from metacompass.v6_baselines import features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation
from metacompass.v8_optimization import internal_donor_mask
from metacompass.v8_train import Study

KNOWN = "reliable_compound_or_lipid_identity"
KERNEL_WEIGHTS = (0., .1, .25)
LIPID = re.compile(r"^(L?PC|L?PE|PI|PS|PA|PG|TG|DG|SM|Cer|CE|FA)\s*[ (:_-]",re.I)
ACCESSION = re.compile(r"^(HMDB[0-9]+|CHEBI:[0-9]+|C[0-9]{5}|[A-Z]{14}-[A-Z]{10}-[A-Z])$",re.I)
ENDPOINT = {"identity":KNOWN, "task":"abundance", "requires_confirmed_no_imputation":True,
            "requires_at_least_independent_fit_donors":8, "unites_aliases":False}


def safe_corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<3 or np.ptp(a[ok])==0 or np.ptp(b[ok])==0:
        return None
    return float(spearmanr(a[ok],b[ok]).statistic)


def donor_measurement(y, donor):
    """One median per donor, keeping missing donor/target observations missing."""
    keys, inv=np.unique(donor,return_inverse=True)
    grouped=np.full((len(keys),y.shape[1]),np.nan)
    for i in range(len(keys)):
        values=y[inv==i]
        finite=np.isfinite(values).any(0)
        grouped[i,finite]=np.nanmedian(values[:,finite],axis=0)
    return keys,grouped


def exact_id(row):
    for key in ("canonical_id","HMDB","KEGG","InChIKey","InChIkey"):
        value=str(row.get(key,"")).strip()
        if ACCESSION.fullmatch(value):
            return value.upper()
    return ""


def candidate_paths(x, q, y, donors, adjacency, view, alpha, weights):
    a,b,kept=features(x,q,view)
    gram,cross=kernels(a,b,"linear")
    sources=np.repeat("single assay",len(y))
    valid=np.isfinite(y).sum(0)>=8
    control=kernel_predict(gram,cross,y,sources,donors,valid,(alpha,),minimum=8)[alpha]
    predictions={w:control.copy() for w in weights}
    for j in np.flatnonzero(valid):
        keep=np.flatnonzero(np.isin(kept,adjacency[j][adjacency[j]>=0]))
        if len(keep)<2:
            continue
        local,local_q=kernels(a[:,keep],b[:,keep],"linear")
        for weight in (w for w in weights if w):
            predictions[weight][:,j]=kernel_predict(gram+weight*local,cross+weight*local_q,y[:,j,None],
                                 sources,donors,np.ones(1,bool),(alpha,),minimum=8)[alpha][:,0]
    return predictions


def ranked_target(y,p):
    return np.array([safe_corr(y[:,i],p[:,i]) if (np.isfinite(y[:,i])&np.isfinite(p[:,i])).sum()>=8
            else None for i in range(y.shape[1])],dtype=object)


def strict_holdout(panel, full_folds, adjacency):
    y,d,x=panel.y_fit,panel.fit_donors,panel.x_fit
    rowsets=[part[panel.fit_rows] for part in full_folds]
    oof={key:np.full(y.shape,np.nan) for key in ("ridge","neighborhood")}
    choices=[]
    for index,test in enumerate(rowsets):
        keep=~test
        view,alpha=choose_ridge(x[keep],y[keep],d[keep],panel.inherited_transform)[0]
        if np.any((adjacency>=0).sum(1)>1):
            perf=defaultdict(list)
            for fit,val in grouped_splits(d[keep],"local-kernel-shrinkage-v1"):
                yy,yv=y[keep][fit],y[keep][val]
                norm=scale(yy,panel.inherited_transform)
                fit_y,val_y=(transform(z,norm,panel.inherited_transform) for z in (yy,yv))
                inner_view,inner_alpha=choose_ridge(x[keep][fit],yy,d[keep][fit],panel.inherited_transform)[0]
                predictions=candidate_paths(x[keep][fit],x[keep][val],fit_y,d[keep][fit],
                                            adjacency,inner_view,inner_alpha,KERNEL_WEIGHTS)
                for w,z in predictions.items():
                    v=correlation(val_y,z,minimum=4)["rho"]
                    if v is not None:
                        perf[w].append(v)
            eligible=[(np.mean(vals),-w) for w,vals in perf.items() if len(vals)==3]
            weight=-max(eligible)[1] if eligible else 0.
        else:
            weight=0.
        norm=scale(y[keep],panel.inherited_transform)
        estimates=candidate_paths(x[keep],x[test],transform(y[keep],norm,panel.inherited_transform),
                                  d[keep],adjacency,view,alpha,tuple(sorted({0.,weight})))
        for key,w in (("ridge",0.),("neighborhood",weight)):
            oof[key][test]=estimates[w]*norm[1]+norm[0]
        choices.append({"fold":index,"weight":weight,"view":view,"penalty":alpha})
    return oof, choices


def panel_stats(panel, ids, annotations, adjacency, reference, source):
    donors,y=donor_measurement(panel.y_fit,panel.fit_donors)
    pred_donors, predictions=donor_measurement(reference,panel.fit_donors)
    assert np.array_equal(donors,pred_donors)
    # Ridge predictability is descriptive OOF evidence and never an endpoint criterion.
    specific=ranked_target(y,predictions)
    data=[]
    for k,(index, identity, target_id) in enumerate(zip(panel.targets,panel.identity,ids,strict=True)):
        values=y[:,k]
        finite=values[np.isfinite(values)]
        _,frequency=np.unique(finite,return_counts=True)
        names=annotations.get(target_id,{})
        lipid=LIPID.match(str(names.get("original_name") or names.get("Standardized.name") or target_id))
        canonical=exact_id(names)
        record={"feature_index":int(index),"identity":str(identity),"assay":panel.task,
                "fit_donors":len(finite),"missing_donor_fraction":1-len(finite)/len(donors),
                "population_variance_in_assay_units":float(np.var(finite,dtype=np.float64)) if len(finite) else None,
                "tie_pair_fraction":float((frequency*(frequency-1)).sum()/(len(finite)*(len(finite)-1))) if len(finite)>1 else None,
                "imputation_status":source,"known_lipid_class":lipid[1].upper() if lipid and identity==KNOWN else None,
                "gpr_neighbor_genes":int((adjacency[k]>=0).sum()),
                "verified_metabolite_endpoint":bool(identity==KNOWN and panel.task=="abundance" and source=="none"
                                                     and len(finite)>=8),
                "ridge_oof_rho":specific[k]}
        if canonical and identity==KNOWN:
            record["exact_shared_identifier"]=canonical
        normalized_name=" ".join(str(names.get("Standardized.name","")).casefold().split())
        formula=re.sub(r"\s+","",str(names.get("Formula","")))
        if identity==KNOWN and normalized_name and formula and not any(c in normalized_name for c in "/;|"):
            record["name_formula_candidate"]=[normalized_name,formula]
        data.append(record)
    return data, y, donors


def run(release, scope, gem, out):
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True)
    contract=json.loads((scope/"contract.json").read_text())
    strata=json.loads((scope/"target_strata.json").read_text())
    inventory=json.loads((release/"data_inventory.json").read_text())["assays"]
    study=Study(release/"prepared",gem,contract["evaluation_seed"],contract["evaluation_targets"],
                added=release/"assays",panel_scope=contract["metabolism_development_panels"],split="inner",
                separate_assays=True)
    manifest={x.label:x for x in study.slices}
    d=study.prepared.donors
    fit=study.fit_mask
    folds=[nested_partition(d,fit,i,2,0,3019)[1] for i in range(3)]
    report, paired, common_values, receipts = {},{}, {}, {}
    for p,_ in load_panels(release,contract,strata,contract["evaluation_seed"],contract["evaluation_targets"]):
        target_path=release/"sparse"/f"{p.name}.axes.npz"
        with np.load(target_path,allow_pickle=False) as f:
            targets=f["targets"][p.targets]
        adjacency=manifest[p.name].anchors[p.targets]
        notes,_=assay_annotations(release,p.name)
        source=inventory[p.name].get("provenance",{}).get("imputation","unverified inherited release")
        if p.name=="FUSCC__abundance":
            source="published upstream imputation; observation-level mask unavailable"
        values, choices=strict_holdout(p,folds,adjacency)
        target_records, donor_y, donor_ids=panel_stats(p,targets,notes,adjacency,values["ridge"],source)
        common_values[p.name]=(donor_y,donor_ids)
        common=((np.isfinite(p.y_fit).sum(0)>=8)&np.isfinite(values["ridge"]).all(0)&
                np.isfinite(values["neighborhood"]).all(0))
        pair={key:checked_prediction(donor=p.fit_donors,profile_row=p.fit_rows,target=p.targets,identity=p.identity,
                  truth=p.y_fit,predicted=matrix,supported=common) for key,matrix in values.items()}
        paired[p.name]=pair
        report[p.name]={"task":p.task,"metadata":source,"targets":target_records,"kernel_folds":choices}
        np.savez_compressed(out/f"{p.name}.npz",rows=p.fit_rows,donors=p.fit_donors,targets=p.targets,truth=p.y_fit,**values)
        receipts[p.name]=file_digest(out/f"{p.name}.npz")
        print(p.name,"mapped",int((adjacency>=0).any(1).sum()),"strict",sum(r["verified_metabolite_endpoint"] for r in target_records),flush=True)
    keys=list(report)
    groups=study_groups(contract,keys)
    draws,sizes=donor_draws({k:paired[k]["ridge"].donor for k in keys},groups,2000,3019)
    stats={}
    for endpoint in ("all","strict_known_metabolites","mapped_only","leave_skcm_out"):
        points,baseline,delta={},{},{}
        for key in keys:
            a,b=(paired[key][name] for name in ("neighborhood","ridge"))
            scope_mask=a.supported.copy()
            if endpoint=="strict_known_metabolites":
                scope_mask &= [r["verified_metabolite_endpoint"] for r in report[key]["targets"]]
            elif endpoint=="mapped_only":
                scope_mask &= [r["gpr_neighbor_genes"]>=2 for r in report[key]["targets"]]
            elif endpoint=="leave_skcm_out" and groups[key]=="CPTAC-SKCM":
                scope_mask[:]=False
            grade=grade_panel({3019:replace(a,supported=scope_mask)},{3019:replace(b,supported=scope_mask)},
                             draws[key],True)
            points[key]=None if grade is None else float(grade["rho"]["left"].mean())
            baseline[key]=None if grade is None else float(grade["rho"]["right"].mean())
            delta[key]=None if grade is None else grade["delta_bootstrap"]
        m,r,ci=(macro(data,keys,contract["task_by_panel"],contract["selection_weights"])
                  for data in (points,baseline,delta))
        stats[endpoint]={"model":m,"ridge":r,"paired_ci95":{k:interval(v) for k,v in ci.items()},"by_panel":points}
    for v in report.values():
        t=[r for r in v["targets"] if r["ridge_oof_rho"] is not None]
        ordered=sorted(t,key=lambda r:r["ridge_oof_rho"])
        quartile=len(t)//4
        covariates=("fit_donors","missing_donor_fraction","tie_pair_fraction","gpr_neighbor_genes",
                    "population_variance_in_assay_units")
        v["predictability_associations"]={k:safe_corr(np.array([i[k] for i in t],dtype=float),
              np.array([i["ridge_oof_rho"] for i in t])) for k in covariates}
        v["low_high_quartile"]={k:[float(np.nanmedian([r[k] for r in block])) if block else None
               for block in (ordered[:quartile],ordered[-quartile:] if quartile else [])] for k in covariates}
    cross_platform=[]
    for a,b in itertools.combinations(keys,2):
        aa, da=common_values[a]
        bb, db=common_values[b]
        shared=np.intersect1d(da,db)
        match={"panels":[a,b],"same_donors":len(shared)}
        for field in ("exact_shared_identifier","name_formula_candidate"):
            indices=[]
            for panel in (a,b):
                ids=defaultdict(list)
                for i,record in enumerate(report[panel]["targets"]):
                    if field in record:
                        ids[json.dumps(record[field],sort_keys=True)].append(i)
                indices.append(ids)
            pairs=[]
            for target in sorted(indices[0].keys()&indices[1].keys()):
                ia,ib=(g[target] for g in indices)
                if len(ia)!=1 or len(ib)!=1:
                    continue
                x=aa[np.searchsorted(da,shared),ia[0]]
                y=bb[np.searchsorted(db,shared),ib[0]]
                n=int((np.isfinite(x)&np.isfinite(y)).sum())
                if n>=8:
                    pairs.append({"identifier":json.loads(target),"same_donor_n":n,"rho":safe_corr(x,y)})
            match[field]=pairs
        cross_platform.append(match)
    json_write(out/"target-quality.json",{"source_sha256":file_digest(Path(__file__)),
              "scope_sha256":file_digest(scope/"contract.json"),"endpoint_definition":ENDPOINT,
              "studies":report,"results":stats,"study_bootstrap_donors":sizes,"cross_platform":cross_platform,
              "private_exports_sha256":receipts})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("release","scope","gem","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(4):
        run(args.release,args.scope,args.gem,args.out)


if __name__=="__main__":
    main()
