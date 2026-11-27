"""Score the two saved GAZE forecasts on the authors' RC18 and RC20 assessment rows."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STUDIES=("RC18","RC20")
MODES=("cohort","cohort_plus_targets")


def assessment_rows(path, rows, columns=None):
    """Decode only the requested coordinates of the author outcome member."""
    with ZipFile(path) as archive, archive.open("targets.npy") as matrix:
        version=np.lib.format.read_magic(matrix)
        readers={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}
        shape,column_major,dtype=readers[version](matrix)
        if len(shape)!=2 or column_major or not np.issubdtype(dtype,np.floating):
            raise ValueError("Unexpected author assessment array layout")
        if len(rows)==0 or rows[0]<0 or rows[-1]>=shape[0] or np.any(np.diff(rows)<=0):
            raise ValueError("Select a strictly increasing set of assessment rows")
        width=shape[1]*dtype.itemsize
        start=matrix.tell()
        if columns is None:
            columns = np.arange(shape[1])
        columns = np.asarray(columns)
        if (columns.ndim != 1 or columns.dtype.kind not in "iu" or not len(columns)
                or columns[0] < 0 or columns[-1] >= shape[1] or np.any(np.diff(columns) <= 0)):
            raise ValueError("Select a strictly increasing set of assessment columns")
        target=np.empty((len(rows),len(columns)),dtype=dtype)
        blocks = np.split(columns, np.flatnonzero(np.diff(columns) != 1) + 1)
        for i,row in enumerate(rows):
            cursor = 0
            for block in blocks:
                matrix.seek(start+int(row)*width+int(block[0])*dtype.itemsize)
                count = len(block)
                target[i,cursor:cursor+count] = np.frombuffer(matrix.read(count*dtype.itemsize),dtype=dtype)
                cursor += count
    return target


def grade(y,pred,ids):
    data=[]
    for j,node in enumerate(ids):
        keep=np.isfinite(y[:,j])
        a,b=y[keep,j],pred[keep,j]
        if len(a)<3 or np.ptp(a)==0:
            continue
        if not np.isfinite(b).all():
            raise ValueError("GAZE lacks a forecast on a chosen graph node")
        rho=0. if np.ptp(b)==0 else float(spearmanr(a,b).statistic)
        r2=float(1-np.sum((a-b)**2)/np.sum((a-a.mean())**2))
        data.append({"node":int(node),"observations":len(a),"spearman":rho,"r2_author_assay_scale":r2})
    rho=[r["spearman"] for r in data]
    r2=[r["r2_author_assay_scale"] for r in data]
    return {"targets":len(data),"observations":sum(r["observations"] for r in data),
            "mean_spearman":float(np.mean(rho)) if rho else None,"median_spearman":float(np.median(rho)) if rho else None,
            "median_r2":float(np.median(r2)) if r2 else None,"per_target":data}


def run(plan, release, forecasts, out):
    spec=json.loads(plan.read_text())["gaze"]
    manifest=pd.read_csv(release/"external/artifacts/phase2_manifest.csv",dtype={"camp_obs_id":str})
    external=manifest[manifest["holdout_cohort"].isin(STUDIES)].sort_values("camp_row_index")
    rows=external["camp_row_index"].to_numpy()
    studies=external["holdout_cohort"].to_numpy()
    if dict(zip(*np.unique(studies,return_counts=True),strict=True))!={"RC18":144,"RC20":76}:
        raise ValueError("Expected the authors' RC18 and RC20 external specimens")
    path=release/"experiments/multihop_main/inputs/assessment.npz"
    with np.load(path,allow_pickle=False) as f:
        nodes=f["nodes"]
        if not np.array_equal(f["sample_ids"][rows],external["camp_obs_id"]):
            raise ValueError("Author RNA/outcome specimen order changed")
    if set(nodes[nodes>=0])!=set(spec["covered_graph_nodes"]):
        raise ValueError("Author assessment node coverage changed")
    result={k:{} for k in STUDIES}
    bundles={}
    for mode in MODES:
        with np.load(forecasts/f"{mode}.npz",allow_pickle=False) as f:
            if not (np.array_equal(f["author_row"],rows) and np.array_equal(f["study"],studies)):
                raise ValueError("Saved prediction rows differ from the authors' external population")
            lookup={node:i for i,node in enumerate(f["graph_node"])}
            wanted=nodes>=0 if mode=="cohort" else np.isin(nodes,spec["heldout_nodes"])
            columns=[lookup[n] for n in nodes[wanted]]
            bundles[mode]=(wanted,f["forecast"][:,columns])
    y=assessment_rows(path,rows)
    for study in STUDIES:
        keep=studies==study
        for mode,(wanted,prediction) in bundles.items():
            result[study][mode]=grade(y[keep][:,wanted],prediction[keep],nodes[wanted]) | {"specimens":int(keep.sum())}
    with out.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","release","forecasts","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
