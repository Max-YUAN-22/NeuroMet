"""Index Tahoe vehicle wells from bounded Parquet footer and column reads."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from metacompass.v71_data import json_write

REVISION="349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
BASE=f"https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/{REVISION}/data"
RANGE_PATTERN=re.compile(r"^content-range: bytes (\d+)-(\d+)/(\d+)",re.I|re.M)
COLUMNS=("sample","cell_line_id")


def byte_range(url,target,count,offset=None):
    request=f"-{count}" if offset is None else f"{offset}-{offset+count-1}"
    command=["curl","-fLsS","--retry","1","--max-time","30","--max-filesize",
             str(max(4096,count)),"--range",request,"-D","-","-o",str(target),url]
    result=subprocess.run(command,capture_output=True,text=True,check=True)
    reply=RANGE_PATTERN.findall(result.stdout)
    if not reply:
        raise ValueError("Source did not honor the byte range")
    first,last,total=map(int,reply[-1])
    expected=total-count if offset is None else offset
    if first!=expected or last-first+1!=count or target.stat().st_size!=count:
        raise ValueError("Source returned a different byte range")
    return total


def inspect(shard,wells,plate,eligible):
    import pyarrow.parquet as pq

    name=f"train-{shard:05d}-of-03388.parquet"
    with TemporaryDirectory(prefix="v8-tahoe-index-") as folder:
        root=Path(folder)
        block=root/"bytes"
        url=f"{BASE}/{name}"
        total=byte_range(url,block,8)
        trailer=block.read_bytes()
        if trailer[-4:]!=b"PAR1":
            raise ValueError("Invalid Parquet trailer")
        footer_len=int.from_bytes(trailer[:4],"little")+8
        if not 8<footer_len<=512*1024:
            raise ValueError("Unexpected Parquet footer length")
        start=total-footer_len
        if byte_range(url,block,footer_len,start)!=total:
            raise ValueError("Object size changed")
        path=root/name
        with path.open("wb") as out:
            out.write(b"PAR1")
            out.seek(start)
            out.write(block.read_bytes())
        meta=pq.ParquetFile(path)
        received=8+footer_len
        counts=Counter()
        fitted_wells=Counter()
        checked=0
        group_budget=512*1024
        for i in range(meta.metadata.num_row_groups):
            group=meta.metadata.row_group(i)
            idx={group.column(j).path_in_schema:j for j in range(group.num_columns)}
            sample=group.column(idx["sample"]).statistics
            group_plate=group.column(idx["plate"]).statistics
            if group_plate and group_plate.has_min_max and not group_plate.min<=plate<=group_plate.max:
                continue
            if group_plate is None or not group_plate.has_min_max or group_plate.min!=plate or group_plate.max!=plate:
                raise ValueError("Expected a plate-specific row group")
            if sample and sample.has_min_max and not any(sample.min<=w<=sample.max for w in wells):
                continue
            # Request only the metadata columns used for well and line membership.
            with path.open("r+b") as out:
                for column in COLUMNS:
                    chunk=group.column(idx[column])
                    offset=min(x for x in (chunk.dictionary_page_offset,chunk.data_page_offset) if x is not None)
                    length=chunk.total_compressed_size
                    if received+length>group_budget:
                        raise ValueError("Per-shard metadata budget exceeded")
                    byte_range(url,block,length,offset)
                    out.seek(offset)
                    out.write(block.read_bytes())
                    received+=length
            data=pq.ParquetFile(path).read_row_group(i,columns=list(COLUMNS)).to_pydict()
            for well,line in zip(data["sample"],data["cell_line_id"],strict=True):
                if well in wells and line in eligible:
                    counts[line]+=1
                    fitted_wells[well]+=1
            checked+=1
        return {"file":name,"bytes":received,"compressed_size":total,"metadata_row_groups":checked,
                "fit_vehicle_cells":sum(counts.values()),"fit_vehicle_lines":len(counts),
                "fit_vehicle_cells_by_well":dict(fitted_wells),"fit_counts":dict(counts)}


def scan(shards,plate,sample_file,conditions,out):
    import pandas as pd

    if not shards or len(shards)!=len(set(shards)) or len(shards)>16:
        raise ValueError("Use at most 16 distinct Tahoe metadata shards per scan")
    manifest=pd.read_parquet(sample_file,columns=["sample","plate","drugname_drugconc"])
    wells=set(manifest.loc[manifest.plate.eq(plate)&manifest.drugname_drugconc.str.contains("DMSO_TF"),"sample"])
    with np.load(conditions,allow_pickle=False) as data:
        eligible=set(data["line"][~data["held"]])
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory=list(pool.map(lambda task:inspect(task,wells,plate,eligible),shards))
    result={"revision":REVISION,"plate":plate,"metadata_bytes":sum(v["bytes"] for v in inventory),
            "requested_shards":len(shards),"rows":sorted(inventory,key=lambda v:-v["fit_vehicle_cells"])}
    json_write(out,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples",type=Path,required=True)
    p.add_argument("--conditions",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--plate",default="plate4")
    p.add_argument("shards",nargs="+",type=int)
    a=p.parse_args()
    result=scan(a.shards,a.plate,a.samples,a.conditions,a.out)
    print(json.dumps({"metadata_bytes":result["metadata_bytes"],"best":[{k:v for k,v in row.items()
                     if k!="fit_counts"} for row in result["rows"][:5]]},indent=2))


if __name__=="__main__":
    main()
