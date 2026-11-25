"""Apply the project's masked RNA MLP to the three-reference renal rotations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from metacompass.metabolic_formal_baselines import MLP, mlp_paths
from metacompass.metabolic_formal_residual import scale, transform
from metacompass.metabolic_unitedmet_native import (
    RENAL, SCOPES, cohort_packets, get_raw_assay, native_rows, reference_ranks,
)
from metacompass.v6_baselines import features
from metacompass.v71_train import correlation


def baseline(x, y, donor, q, configs):
    a,b,_ = features(x,q,"log")
    center,sd = scale(y,False)
    paths = mlp_paths(a,b,transform(y,(center,sd),False),donor,configs,(3019,))
    return {key:p[0]*sd+center for key,p in paths.items()}


def run(inputs, assays, author_map, out):
    bundle=cohort_packets(inputs)
    mapping=pd.read_csv(author_map,usecols=["sub_dir","RNAID","MetabID"])
    aliases={s:dict(zip(t["RNAID"],t["MetabID"],strict=True)) for s,t in mapping.groupby("sub_dir")}
    for scope in SCOPES:
        for query in RENAL:
            use=native_rows(bundle,query,scope)
            ref=[]
            for study,suffix in RENAL.items():
                if study!=query:
                    p=bundle[study]
                    rows=use[study]
                    raw=get_raw_assay(assays/f"matched_Harmonized_{suffix}.csv",p,aliases[study])[rows]
                    donors=np.where(p["donor"]!="",p["donor"],p["sample"])[rows]
                    ref.append((np.log1p(p["x"][rows]),reference_ranks(raw),donors))
            scores={option:[] for option in MLP}
            def pool(studies):
                x,y,d=zip(*studies,strict=True)
                return np.vstack(x),np.vstack(y),np.concatenate(d)
            for i,(x_val,y_val,d_val) in enumerate(ref):
                x,y,d=pool([r for j,r in enumerate(ref) if i!=j])
                if set(d)&set(d_val):
                    raise ValueError("Reference-level validation contains a fitting donor")
                for key,pred in baseline(x,y,d,x_val,MLP).items():
                    rho=correlation(y_val,pred,minimum=8)["rho"]
                    if rho is not None:
                        scores[key].append(rho)
            candidates=[(np.mean(v),-k[0],k) for k,v in scores.items() if len(v)==len(ref)]
            if not candidates:
                raise ValueError("No configuration received a finite score in all reference studies")
            picked=max(candidates)[-1]
            p=bundle[query]
            ix=use[query]
            x,y,d=pool(ref)
            q_donor=np.where(p["donor"]!="",p["donor"],p["sample"])[ix]
            if set(d)&set(q_donor):
                raise ValueError("Reference and query donors overlap")
            pred=baseline(x,y,d,np.log1p(p["x"][ix]),(picked,))[picked]
            dest=out/scope/query
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/"predictions.npz",mlp=pred,sample=p["sample"][ix],
                                donor=p["donor"][ix],targets=p["target_axis"])
            (dest/"fit.json").write_text(json.dumps({"hidden":picked[0],"weight_decay":picked[1],
                "optimizer_updates":140,"seed":3019,"inner_scores":{str(k):v for k,v in scores.items()},
                "query_outcomes_read":0,"reference_studies":list(k for k in RENAL if k!=query)},indent=2)+"\n")
            print(scope,query,picked,len(pred),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","assays","author-map","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    os.umask(0o077)
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(**vars(parser.parse_args()))
