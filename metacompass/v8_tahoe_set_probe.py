"""Compare matched treated-cell sets with independently sampled Tahoe vehicle wells."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from metacompass.v71_data import json_write
from metacompass.v8_tahoe_matched import treatment


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str,parts)).encode()).digest()[:8],"big")


def energy(x,y):
    """Two-sample U-statistic with off-diagonal within-well distances."""
    return float(2*cdist(x,y).mean()-pdist(x).mean()-pdist(y).mean())


def probe(paths,samples,gene_map,conditions,limit_bytes,count=32):
    import pyarrow.parquet as pq

    total=sum(path.stat().st_size for path in paths)
    if total>limit_bytes or count<2:
        raise ValueError("Invalid cell-set sample or input budget")
    meta=pd.read_parquet(samples,columns=["sample","plate","drugname_drugconc"])
    meta["vehicle"]=meta.drugname_drugconc.str.contains("DMSO_TF",regex=False)
    meta["treated"]=meta.drugname_drugconc.map(treatment).notna()
    gene=pd.read_parquet(gene_map,columns=["ensembl_id","token_id"]).drop_duplicates()
    unique=gene[~gene.ensembl_id.duplicated(keep=False)]
    tokens=unique.set_index("ensembl_id").token_id.to_dict()
    with np.load(conditions,allow_pickle=False) as data:
        eligible=set(data["line"][~data["held"]])
        genes=[g for g in data["vocabulary"][data["response_axis"]] if g in tokens]
    positions={tokens[g]:i for i,g in enumerate(genes)}
    rows=[]
    for idx,path in enumerate(paths):
        frame=pq.read_table(path,columns=["sample","plate","cell_line_id"]).to_pandas()
        frame["shard"]=idx
        frame["row"]=np.arange(len(frame))
        rows.append(frame[frame.cell_line_id.isin(eligible)])
    joined=pd.concat(rows,ignore_index=True).merge(meta,on=["sample","plate"],validate="many_to_one")
    wells={}
    comparisons={}
    for (plate,line),block in joined.groupby(["plate","cell_line_id"],sort=True):
        vehicle=[name for name,part in block[block.vehicle].groupby("sample") if len(part)>=count]
        treated=[name for name,part in block[block.treated].groupby("sample") if len(part)>=count]
        if len(vehicle)<2 or not treated:
            continue
        vehicle=sorted(vehicle)[:2]
        selected=sorted(treated,key=lambda name:stable_seed(line,name,"well-selection"))[:4]
        comparisons[plate,line]=(vehicle,selected)
        for name in vehicle+selected:
            part=block[block["sample"].eq(name)]
            rng=np.random.default_rng(stable_seed(plate,line,name,"cell-selection"))
            taken=part.iloc[rng.choice(len(part),count,replace=False)]
            wells[plate,line,name]=[tuple(row) for row in taken[["shard","row"]].to_numpy()]
    if not wells:
        raise ValueError("No fitting line has independently covered matched vehicle wells")
    by_shard={}
    for records in wells.values():
        for idx,row in records:
            by_shard.setdefault(idx,set()).add(row)
    profiles={}
    for idx,records in by_shard.items():
        ordered=sorted(records)
        cells=pq.ParquetFile(paths[idx]).read(columns=["genes","expressions"]).take(ordered)
        for row,features,raw in zip(ordered,cells["genes"].to_pylist(),cells["expressions"].to_pylist(),strict=True):
            x=np.asarray(raw[1:],dtype=np.float32)
            if (len(raw)!=len(features) or raw[0]!=-2 or features[0]!=1 or not np.isfinite(x).all()
                    or (x<0).any() or np.any(x!=np.floor(x)) or x.sum()<=0):
                raise ValueError("Unexpected source count encoding")
            expression=np.zeros(len(genes),np.float32)
            for key,value in zip(features[1:],np.log1p(x*(1e4/x.sum())),strict=True):
                if key in positions:
                    expression[positions[key]]=value
            profiles[idx,row]=expression
    null,treated,delta=[],[],[]
    for (plate,line),(controls,exposures) in comparisons.items():
        def take(well):
            return np.stack([profiles[key] for key in wells[plate,line,well]])
        left,right=map(take,controls)
        base=energy(left,right)
        changes=[]
        for well in exposures:
            exposed=take(well)
            value=.5*(energy(exposed,left)+energy(exposed,right))
            treated.append(value)
            changes.append(value-base)
        null.append(base)
        delta.append(float(np.median(changes)))
    return {"bytes":total,"shards":len(paths),"profiles_extracted":len(profiles),"response_genes":len(genes),
            "cells_per_well_set":count,"fitting_line_plate_contexts":len(null),"treated_well_sets":len(treated),
            "control_well_pairs":len(null),"median_vehicle_vs_vehicle_energy":float(np.median(null)),
            "median_treated_vs_vehicle_energy":float(np.median(treated)),
            "median_within_line_treated_minus_vehicle_energy":float(np.median(delta)),
            "contexts_positive_median_excess_energy":sum(v>0 for v in delta),
            "protocol":"Training lines only, separate DMSO wells, matched plate, log1p counts per 10,000; descriptive",
            "scope":"Single-plate feasibility with shared wells across lines; no predictive model or independent validation"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("samples","gene-map","conditions","out"):
        p.add_argument("--"+label,type=Path,required=True)
    p.add_argument("--max-mib",type=int,default=550)
    p.add_argument("shards",nargs="+",type=Path)
    args=p.parse_args()
    report=probe(args.shards,args.samples,args.gene_map,args.conditions,args.max_mib*2**20)
    json_write(args.out,report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
