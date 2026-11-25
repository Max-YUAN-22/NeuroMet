"""Canonical cell-line overlap and assay-specific panels for MetaCOMPASS v8."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.v71_data import json_write
from metacompass.v71_train import Dataset

MODEL = re.compile(r"ACH-[0-9]{6}")


def exact_alias(frame, field, normalization=str):
    groups = {}
    for identifier, alias in zip(frame.ModelID, frame[field], strict=True):
        if pd.notna(alias) and alias:
            groups.setdefault(normalization(alias), set()).add(identifier)
    return {key: next(iter(ids)) for key, ids in groups.items() if len(ids) == 1}


def name_key(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def cell_line_rows(base, model):
    with np.load(base.root/"split.npz", allow_pickle=False) as split:
        indexed = {value:i for i,value in enumerate(split["row"])}
    by_model = {}
    for row in model.itertuples():
        group = "depmap/"+row.PatientID if pd.notna(row.PatientID) else "unresolved/"+row.ModelID
        key = hashlib.sha256(f"{group}/{row.ModelID}".encode()).hexdigest()
        if key in indexed:
            by_model[row.ModelID] = indexed[key]
    return by_model


def enter(values, identities):
    keep = np.flatnonzero([isinstance(k,str) and MODEL.fullmatch(k) is not None for k in identities])
    values = values.iloc[keep].copy()
    values.index = pd.Index(np.asarray(identities,dtype=object)[keep],name="ModelID")
    # Preserve unresolved repeat measurements in the raw source. Remove duplicates
    # from this one-profile assay contract unless rows are strictly identical.
    repeated = values.index.duplicated(keep=False)
    return values.loc[~repeated], {"source_rows":len(identities),"resolved_rows":len(keep),
                                  "ambiguous_repeats_omitted":int(repeated.sum())}


def get_procan(root, model):
    values=pd.read_csv(root/"procan-matrix.tsv",sep="\t",index_col="Project_Identifier")
    manifest=pd.read_csv(root/"procan-mapping.tsv",sep="\t",dtype=str).set_index("Project_Identifier")
    aliases=exact_alias(model,"SangerModelID",name_key)
    known=manifest.SIDM.reindex(values.index).map(lambda x: aliases.get(name_key(x)) if pd.notna(x) else None)
    return enter(values,known.tolist())


def get_tmt(root, model):
    values=pd.read_csv(root/"ccle-tmt.csv.gz",low_memory=False)
    aliases=exact_alias(model,"CCLEName",name_key)
    columns=[col for col in values if "_TenPx" in col and not col.startswith("TenPx")]
    labels=[aliases.get(name_key(col.rsplit("_TenPx",1)[0])) for col in columns]
    selected=values.Gene_Symbol.fillna("").astype(str)
    unique=~selected.duplicated(keep=False)&selected.ne("")
    q=values.loc[unique,columns].T
    q.columns=selected[unique].to_numpy()
    return enter(q,labels)


def get_prism(root, model):
    drug=pd.read_csv(root/"prism-compounds.csv",index_col="IDs")
    line=pd.read_csv(root/"prism-lines.csv")
    values=pd.read_csv(root/"prism-matrix.csv",index_col=0).T
    reported = set(line.depmap_id.dropna()) & set(model.ModelID)
    recognized = values.columns.isin(drug.index)
    assay, receipt = enter(values.loc[:, recognized], [key if key in reported else None for key in values.index])
    receipt["compounds_absent_from_metadata"] = int((~recognized).sum())
    receipt["models_absent_from_screen_metadata"] = len(set(values.index)-set(line.depmap_id.dropna()))
    return assay, receipt


def audit_cherkaoui(root,model):
    path=root/"cherkaoui-CellosaurusRRID.tsv"
    data=pd.read_csv(path,sep="\t",header=None,dtype=str)
    aliases=exact_alias(model,"RRID",name_key)
    for col in data:
        matches=data[col].fillna("").str.extract(r"(CVCL_[A-Z0-9]{4})",expand=False).str.upper()
        if matches.notna().sum() > len(data)//2:
            map_values=matches.map(lambda x:aliases.get(name_key(x)) if pd.notna(x) else None)
            audit={"rrid_records":int(matches.notna().sum())}
            matrix=root/"cherkaoui-metabolomicsData.xlsx"
            if matrix.is_file():
                book=pd.ExcelFile(matrix)
                injections=pd.read_excel(book,sheet_name="injections",usecols=["dsIdx","dsActive","dsPert"])
                ions=pd.read_excel(book,sheet_name="ions",usecols=["ionIdx","ionActive"])
                header=pd.read_excel(book,sheet_name="intensities1",nrows=0)
                rx=set(injections.dsIdx)
                intensity_injections={int(str(c).split(" / ",1)[0]) for c in header.columns
                                      if re.match(r"^\d+ / ",str(c))}
                if not intensity_injections.issubset(rx):
                    raise ValueError("Cherkaoui intensity columns do not match injection IDs")
                audit.update(injections=len(injections),intensity_injections=len(intensity_injections),
                             active_injections=int(injections.dsActive.astype(bool).sum()),
                             annotated_ion_rows=len(ions),active_ion_rows=int(ions.ionActive.astype(bool).sum()))
            return set(map_values.dropna()),audit
    raise ValueError("No uniquely identifiable Cellosaurus column")


def lipid_panel(base, original):
    from metacompass.v5_data import V5Data
    from metacompass.v6_corpus_fuscc import paired_runs, SHEET
    archive=original/"data/v6/source/fuscc"/SHEET
    x=pd.read_excel(archive,sheet_name="Table S2",skiprows=1)
    annotations=pd.read_excel(archive,sheet_name="Table S4",skiprows=1)
    source=V5Data(original/"data/v3",original/"artifacts/metabolic-v3-training/corpus")
    runs=paired_runs(source)
    panel=base.panels["FUSCC__abundance"]
    if len(runs)!=len(panel.row) or not x.Peak.is_unique:
        raise ValueError("Lipidomics and inherited donor contracts disagree")
    columns=[name+"_T" for name in runs.donor]
    observed=set(x.columns)
    if not set(columns).issubset(observed):
        raise ValueError("Missing matched tumor lipidomics sample")
    return {"rna_matched_donors":len(columns),"fitting_fold_candidates":len(panel.fit),
            "development_fold_candidates":len(panel.query),"lipid_peaks":len(x),
            "annotation_rows":len(annotations),"role":"held target inventory, excluded from teacher and student"}


def assay_anchors(raw, key, columns, gene_position):
    empty=np.full((len(columns),1),-1,np.int64)
    if key=="CCLE_TMT":
        return np.array([[gene_position.get(g,-1)] for g in columns],dtype=np.int64)
    if key=="ProCan":
        association=pd.read_csv(raw/"ccle-tmt.csv.gz",usecols=["Uniprot_Acc","Gene_Symbol"],dtype=str).dropna()
        association=association.drop_duplicates()
        association=association[~association.Uniprot_Acc.duplicated(keep=False)].set_index("Uniprot_Acc")
        accession_to_gene=association.Gene_Symbol.to_dict()
        for i,col in enumerate(columns):
            accession,sep,_=col.partition(";")
            if sep:
                empty[i,0]=gene_position.get(accession_to_gene.get(accession),-1)
        return empty
    if key=="PRISM":
        metadata=pd.read_csv(raw/"prism-compounds.csv",usecols=["IDs","repurposing_target"],dtype=str).dropna()
        metadata=metadata.drop_duplicates()
        metadata=metadata[~metadata.IDs.duplicated(keep=False)].set_index("IDs")
        targets=metadata.repurposing_target.to_dict()
        matches=[sorted({gene_position[symbol] for raw_symbol in re.split(r"[,;|]",targets.get(col,""))
                         if (symbol:=raw_symbol.strip()) in gene_position and gene_position[symbol]>=0})
                 for col in columns]
        arr=np.full((len(columns),max(1,max(map(len,matches)))), -1, np.int64)
        for i,names in enumerate(matches):
            arr[i,:len(names)]=names
        return arr
    return empty


def prepare(prepared, raw, original, out):
    out.mkdir(parents=True,exist_ok=True)
    model=pd.read_csv(original/"data/v3/source/ccle/Model.csv",dtype=str)
    base=Dataset(prepared,None,raw_only=True)
    rowmap=cell_line_rows(base,model)
    g={name:i for i,name in enumerate(base.receipt["bulk_axis"])}
    annotation=pd.read_csv(original/"data/raw/compass_gene_map.csv",dtype=str)
    symbols=annotation.dropna(subset=["gene_name","ensid"])
    symbols=symbols[~symbols.gene_name.duplicated(keep=False)].set_index("gene_name").ensid
    biomarker={s:g.get(k,-1) for s,k in symbols.items()}
    assays, coverage, canonical_all={}, {}, {}
    sets={"RNA":set(rowmap.values()),"CCLE_abundance":set(base.panels["CCLE__abundance"].row),
          "Chronos":set(base.panels["DepMap__dependency"].row)}
    for key,reader,task in (("ProCan",get_procan,"protein"),("CCLE_TMT",get_tmt,"protein"),("PRISM",get_prism,"drug")):
        measures, receipt=reader(raw,model)
        eligible=sorted(set(measures.index)&set(rowmap))
        positions=np.array([rowmap[identifier] for identifier in eligible],dtype=np.int64)
        positions_by_alias={}
        for identifier in eligible:
            r=rowmap[identifier]
            positions_by_alias.setdefault(base.donors[r],[]).append((identifier,r))
        eligible=[min(candidates)[0] for candidates in positions_by_alias.values()]
        positions=np.array([rowmap[identifier] for identifier in eligible],dtype=np.int64)
        sets[key]=set(positions)
        measured=measures.loc[eligible].to_numpy(np.float32)
        keep=np.isfinite(measured[~base.held[positions]]).sum(0)>=8
        anchors=assay_anchors(raw,key,measures.columns,biomarker)
        np.savez_compressed(out/f"{key}.npz",rows=positions,targets=measured[:,keep],
                            gene_anchor=anchors[keep],task=np.asarray(task))
        coverage[key]={**receipt,"resolved_model_ids":len(measures),"exact_RNA_models":int(sum(k in rowmap for k in measures.index)),
                       "canonical_RNA_donors":len(positions),"fit":int((~base.held[positions]).sum()),
                       "development":int(base.held[positions].sum()),"training_supported_targets":int(keep.sum()),
                       "exact_gene_anchors":int((anchors[keep]>=0).any(1).sum())}
        canonical_all[key]=set(measures.index)
    if (raw/"cherkaoui-CellosaurusRRID.tsv").exists():
        identifiers,inventory=audit_cherkaoui(raw,model)
        sets["Cherkaoui"]=set(rowmap[item] for item in identifiers if item in rowmap)
        canonical_all["Cherkaoui"]=identifiers
        coverage["Cherkaoui"]={**inventory,"exact_model_ids":len(identifiers),
                                "RNA_overlap":len(sets["Cherkaoui"]),
                                "role":"alias inventory only; independent exposure and matrix QC pending"}
    canonical={name:{base.donors[row] for row in rows} for name,rows in sets.items()}
    common={a:{b:len(v&canonical[b]) for b in canonical} for a,v in canonical.items()}
    report={"source_inventory":coverage,"canonical_overlap_among_prepared_RNA_donors":common,
            "source_model_id_overlap_before_RNA_filter":{
                a:{b:len(v&canonical_all[b]) for b in canonical_all} for a,v in canonical_all.items()},
            "prepared_rna_sha256":base.digest,"prior_cell_line_report":{"rna_profiles":len(rowmap)},
            "FUSCC_lipidomics":lipid_panel(base,original),
            "checksums":{p.name:file_digest(p) for p in raw.iterdir()
                         if p.is_file() and p.stat().st_size and p.suffix not in {".part",".log",".h5ad"}}}
    json_write(out/"coverage.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared","raw","original","out"):
        parser.add_argument("--"+arg,required=True,type=Path)
    cfg=parser.parse_args()
    print(json.dumps(prepare(cfg.prepared,cfg.raw,cfg.original,cfg.out),indent=2))


if __name__=="__main__":
    main()
