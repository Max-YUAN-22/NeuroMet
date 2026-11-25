"""Bounded streaming count aggregation for public Tahoe plate partitions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write

FIELDS=("genes","expressions","cell_line_id","plate","sample","drug")


def batches(paths, batch_size):
    for path in paths:
        if path.suffix==".json":
            # An official Dataset Viewer page can validate the schema and raw aggregation.
            data=json.loads(path.read_text())
            yield [entry["row"] for entry in data["rows"]]
        else:
            import pyarrow.parquet as pq
            table=pq.ParquetFile(path)
            for batch in table.iter_batches(batch_size=batch_size,columns=FIELDS):
                yield batch.to_pylist()


def aggregate(inputs, genes_path, out, cap, size=512):
    import pyarrow.parquet as pq

    table=pq.read_table(genes_path,columns=["token_id"])
    genes=np.asarray(table["token_id"].combine_chunks())
    if len(np.unique(genes))!=len(genes):
        raise ValueError("Expected a unique gene-token vocabulary")
    axis=np.sort(genes)
    mapping={int(g):j for j,g in enumerate(axis)}
    groups,counts={},Counter()
    total=None
    n=0
    for batch in batches(inputs,size):
        rows,cols,vals=[],[],[]
        for state in batch[:cap-n]:
            group=tuple(state[name] for name in ("cell_line_id","plate","sample","drug"))
            if any(not isinstance(field,str) or not field for field in group):
                raise ValueError("Incomplete sample, plate, intervention or line metadata")
            row=groups.setdefault(group,len(groups))
            counts[group]+=1
            genes,raw=state["genes"],state["expressions"]
            if len(genes)!=len(raw) or len(genes)<2:
                raise ValueError("Inconsistent raw sparse observation")
            # Tahoe's documented first entry is a CLS marker.
            for gid,value in zip(genes[1:],raw[1:],strict=True):
                if int(gid) not in mapping or not np.isfinite(value) or value<0 or round(value)!=value:
                    raise ValueError("Unexpected gene or noninteger Tahoe count after CLS removal")
                rows.append(row)
                cols.append(mapping[int(gid)])
                vals.append(int(value))
            n+=1
        new=sparse.csr_matrix((vals,(rows,cols)),shape=(len(groups),len(axis)),dtype=np.int64)
        if total is None:
            total=new
        else:
            total.resize(new.shape)
            total=total+new
        if n>=cap:
            break
    if not n:
        raise ValueError("No usable Tahoe cells")
    out.mkdir(parents=True,exist_ok=True)
    sparse.save_npz(out/"sums.npz",total)
    np.save(out/"gene_tokens.npy",axis,allow_pickle=False)
    labeled=[{"cell_line_id":line,"plate":plate,"sample":sample,"drug":drug,"cells":counts[(line,plate,sample,drug)]}
             for line,plate,sample,drug in groups]
    json_write(out/"conditions.local.json",labeled)
    valid_controls={(x["cell_line_id"],x["plate"]) for x in labeled if x["drug"]=="DMSO_TF"}
    report={"cells_read":n,"limited_read":n==cap,"assay_groups":len(groups),
            "lines":len({x["cell_line_id"] for x in labeled}),
            "samples":len({x["sample"] for x in labeled}),"genes_in_vocabulary":len(axis),
            "control_line_plate_contexts":len(valid_controls),
            "noncontrol_groups_with_matched_vehicle":sum(x["drug"]!="DMSO_TF" and
                (x["cell_line_id"],x["plate"]) in valid_controls for x in labeled),
            "output":"raw CSR sums; sample rows preserved for dose and replicate joins",
            "shard_sha256":{x.name:file_digest(x) for x in inputs}}
    json_write(out/"coverage.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",nargs="+",type=Path)
    p.add_argument("--genes",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--max-cells",type=int,required=True)
    p.add_argument("--batch",type=int,default=512)
    cfg=p.parse_args()
    if min(cfg.max_cells,cfg.batch)<1:
        p.error("Use positive batch and acquisition caps")
    print(json.dumps(aggregate(cfg.input,cfg.genes,cfg.out,cfg.max_cells,cfg.batch),indent=2))


if __name__=="__main__":
    main()
