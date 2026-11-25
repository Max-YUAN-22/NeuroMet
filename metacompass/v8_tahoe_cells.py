"""Bounded feasibility audit of same-plate single-cell Tahoe expression sets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write
from metacompass.v8_tahoe_matched import treatment


def audit(shards, samples, downstream, limit_bytes):
    import pyarrow.parquet as pq

    if not shards or len(set(shards))!=len(shards):
        raise ValueError("Expected distinct bounded Tahoe shards")
    total_bytes=sum(p.stat().st_size for p in shards)
    if total_bytes>limit_bytes:
        raise ValueError("Tahoe cell pilot exceeded its compressed input byte budget")
    metadata=pd.read_parquet(samples,columns=["sample","plate","drugname_drugconc"])
    if not metadata["sample"].is_unique:
        raise ValueError("Tahoe sample mapping is ambiguous")
    metadata["vehicle"]=metadata.drugname_drugconc.str.contains("DMSO_TF",regex=False)
    metadata["treatment"]=metadata.drugname_drugconc.map(treatment)
    with np.load(downstream,allow_pickle=False) as conditions:
        eligible=set(conditions["line"][~conditions["held"]])
    groups=[]
    for path in shards:
        row=pq.read_table(path,columns=["sample","plate","cell_line_id"]).to_pandas()
        row["file"]=path.name
        row["file_row"]=np.arange(len(row))
        groups.append(row)
    cells=pd.concat(groups,ignore_index=True)
    cells=cells.merge(metadata,on=["sample","plate"],how="left",validate="many_to_one")
    if cells.drugname_drugconc.isna().any():
        raise ValueError("Missing author sample metadata for cells")
    vehicles=cells[cells.vehicle].groupby(["plate","cell_line_id"]).agg(
        vehicle_cells=("sample","size"),vehicle_wells=("sample","nunique"))
    treated=cells[cells.treatment.notna()].groupby(["plate","cell_line_id","sample"]).size().rename("treated_cells")
    paired=treated.to_frame().join(vehicles,on=["plate","cell_line_id"]).dropna()
    training=paired.loc[paired.index.get_level_values("cell_line_id").isin(eligible)]
    tiers={}
    for n in (16,32,64,128,512):
        adequate=paired[(paired.vehicle_cells>=n)&(paired.treated_cells>=n)]
        fit=training[(training.vehicle_cells>=n)&(training.treated_cells>=n)]
        tiers[str(n)]={"matched_line_wells":len(adequate),"fitting_line_wells":len(fit),
                       "fitting_cell_lines":fit.index.get_level_values("cell_line_id").nunique(),
                       "matched_with_multiple_vehicle_wells":int((adequate.vehicle_wells>=2).sum())}
    sample=cells[cells.vehicle & cells.cell_line_id.isin(eligible)].head(128)
    sizes=[]
    for path in shards:
        take=sample.loc[sample.file==path.name,"file_row"].to_numpy()
        if not len(take):
            continue
        column=pq.ParquetFile(path).read(columns=["genes","expressions"]).take(take)
        for genes,expr in zip(column["genes"].to_pylist(),column["expressions"].to_pylist(),strict=True):
            values=np.asarray(expr)
            if (len(genes)!=len(values) or not len(genes) or genes[0]!=1 or values[0]!=-2
                    or not np.isfinite(values[1:]).all() or (values[1:]<0).any()):
                raise ValueError("Invalid released sparse single-cell expression")
            sizes.append(len(genes)-1)
    return {"compressed_bytes":total_bytes,"budget_bytes":limit_bytes,"shards":len(shards),"cells":len(cells),
            "plates":sorted(cells.plate.unique()),"vehicle_cells":int(cells.vehicle.sum()),
            "vehicle_wells":int(cells.loc[cells.vehicle,"sample"].nunique()),
            "treated_wells":int(cells.loc[cells.treatment.notna(),"sample"].nunique()),
            "same_line_plate_matched_treated_line_wells":len(paired),"pairing_thresholds":tiers,
            "sparse_vectors_checked":len(sizes),"median_sparse_positions":float(np.median(sizes)) if sizes else None,
            "raw_files_sha256":{path.name:file_digest(path) for path in shards}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ("samples","downstream","out"):
        parser.add_argument("--"+label,required=True,type=Path)
    parser.add_argument("--max-mib",type=int,default=360)
    parser.add_argument("shards",nargs="+",type=Path)
    args=parser.parse_args()
    result=audit(args.shards,args.samples,args.downstream,args.max_mib*2**20)
    json_write(args.out,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
