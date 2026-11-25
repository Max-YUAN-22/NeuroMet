"""Matched raw-RNA Ridge and optional frozen-context regression for v8."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from metacompass.v6_baselines import STRENGTHS, features, kernel_predict, kernels
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation
from metacompass.v8_data import cell_line_rows
from metacompass.v8_train import Study


def lineage_scores(y,p,lineage):
    results={}
    for name in sorted(set(lineage)):
        if not name:
            continue
        keep=lineage==name
        if keep.sum()>=8:
            results[name]={"donors":int(keep.sum()),**correlation(y[keep],p[keep])}
    all_rho=[v["rho"] for v in results.values() if v["rho"] is not None]
    return {"lineage_macro":float(np.mean(all_rho)) if all_rho else None,"strata":results}


def baseline(study, original, frozen=None):
    source=pd.read_csv(original/"data/v3/source/ccle/Model.csv",dtype=str)
    rowmap=cell_line_rows(study.prepared,source)
    cell_lineage={rowmap[m]:str(lineage) for m,lineage in zip(source.ModelID,source.OncotreeLineage,strict=True)
                  if m in rowmap and pd.notna(lineage)}
    output={}
    x=study.x[:,study.keep] if frozen is None and len(study.keep)<len(study.axis) else study.x if frozen is None else frozen
    for panel in study.slices:
        probes=study.probes[panel.label][1]
        y=panel.y[:,probes]
        train, query=panel.train,panel.dev
        if not len(query):
            continue
        donors=study.prepared.donors[panel.global_rows]
        is_inner=np.array([hashlib.sha256(f"v8-ridge/{d}".encode()).digest()[0]<52 for d in donors[train]])
        fit, validation=train[~is_inner],train[is_inner]
        results=[]
        transformations=("log","rank") if frozen is None else ("contextual",)
        for transformation in transformations:
            a,b,_=features(x[panel.global_rows[fit]],x[panel.global_rows[validation]],transformation)
            ga,gb=kernels(a,b,"linear")
            paths=kernel_predict(ga,gb,y[fit],np.repeat(panel.label,len(fit)),donors[fit],
                                 np.isfinite(y[fit]).sum(0)>=8,STRENGTHS,minimum=8)
            for strength,prediction in paths.items():
                cv=correlation(y[validation],prediction,minimum=4)["rho"]
                if cv is not None:
                    results.append((cv,transformation,strength))
        if not results:
            continue
        score,view,strength=max(results)
        a,b,features_kept=features(x[panel.global_rows[train]],x[panel.global_rows[query]],view)
        ga,gb=kernels(a,b,"linear")
        outcome=kernel_predict(ga,gb,y[train],np.repeat(panel.label,len(train)),donors[train],
                              np.isfinite(y[train]).sum(0)>=8,(strength,),minimum=8)[strength]
        local=np.array([cell_lineage.get(k,"") for k in panel.global_rows[query]])
        output[panel.label]={"development":correlation(y[query],outcome),
                             "within_lineage":lineage_scores(y[query],outcome,local),
                             "inner_selection":score,"view":view,"penalty":strength,
                             "input_features":len(features_kept),"fit_donors":len(set(donors[train]))}
        print(panel.label,output[panel.label]["development"],flush=True)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("prepared","original","out"):
        p.add_argument("--"+label,type=Path,required=True)
    p.add_argument("--added",type=Path)
    p.add_argument("--context",type=Path)
    p.add_argument("--panel-scope",type=Path)
    p.add_argument("--separate-assays",action="store_true")
    p.add_argument("--max-genes",type=int)
    p.add_argument("--seed",type=int,default=3019)
    p.add_argument("--targets",type=int,default=64)
    p.add_argument("--split",choices=("outer","inner"),default="outer")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    with threadpool_limits(args.threads):
        study=Study(args.prepared,None,args.seed,args.targets,args.context,args.added,
                    max_genes=args.max_genes,split=args.split,separate_assays=args.separate_assays,
                    panel_scope=json.loads(args.panel_scope.read_text()) if args.panel_scope else None)
        data={"ridge_raw":baseline(study,args.original)}
        if study.context is not None:
            # Run the same selection protocol on mask-aware gene-block contextual summaries.
            summaries=[]
            groups=np.array_split(np.arange(study.context.shape[1]),64)
            for rows in np.array_split(np.arange(len(study.x)),max(1,len(study.x)//32)):
                h=study.context[rows].astype(np.float32)
                summaries.append(np.concatenate([h[:,group].mean(1) for group in groups],axis=1))
            data["ridge_contextual"]=baseline(study,args.original,np.concatenate(summaries))
        json_write(args.out,data)


if __name__=="__main__":
    main()
