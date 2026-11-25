"""Audit extension cohorts on their source scales and preserve curated IDs."""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.human_gem import stable_gene
from data_pipeline.metabolic_v3 import (CCLE_GENE, chemical_indexes, gene_index, harmonize_met, json_file,
                                       stable_id, xref_terms)
from metacompass.unitedmet_reference import sha256


def extension_axis(table, row_axis, label):
    if table.index.hasnans or not table.index.is_unique or not table.columns.is_unique:
        raise ValueError(f"{label} must have unique {row_axis} and feature identifiers")


def save_assays(output, x, y, samples, gene_ids, compounds):
    if not x.index.equals(y.index) or len(samples)!=len(x):
        raise ValueError("Extension assay axes differ")
    for label, data in (("rna",x),("metabolite",y)):
        vals=data.to_numpy(dtype=np.float32)
        if np.isinf(vals).any():
            raise ValueError(f"Nonfinite {label} values")
        np.savez_compressed(output/f"{label}.local.npz",value=vals,observed=np.isfinite(vals))
    samples.to_csv(output/"sample_registry.local.csv",index=False)
    gene_ids.to_csv(output/"gene_registry.csv",index=False)
    json_file(output/"metabolite_registry.json",compounds)


def assay_counts(x,y,genes,compounds):
    return {"genes":x.shape[1],"metabolites":y.shape[1],
            "observed_genes":int(x.notna().any().sum()), "observed_metabolites":int(y.notna().any().sum()),
            "missing_fraction_rna":float(x.isna().to_numpy().mean()),
            "missing_fraction_metabolites":float(y.isna().to_numpy().mean()),
            "gem_genes_unique":int(genes.gem_ensembl.ne("").sum()),
            "gem_metabolites_unique":sum(r["status"].startswith("matched") for r in compounds)}


def assay_metabolites(columns, network, reference=None, prefix=""):
    parents,names,ids=chemical_indexes(network)
    refs=reference or {}
    return [{"feature":name,"id":stable_id("met",prefix+name),
             **harmonize_met(name,parents,names,refs.get(name),ids)} for name in columns]


def ccle(source, network, output):
    output.mkdir(parents=True,exist_ok=False)
    models_path=source/"Model.csv"
    rna_path=source/"OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    met_path=source/"CCLE_metabolomics_20190502.csv"
    meta=pd.read_csv(models_path,dtype=str).set_index("ModelID")
    ext=pd.read_csv(met_path,dtype={"DepMap_ID":str})
    columns=ext.columns[2:].tolist()
    if set(ext.columns[:2])!={"DepMap_ID","CCLE_ID"}:
        raise ValueError("CCLE release annotations changed")
    missing_id=int(ext.DepMap_ID.isna().sum())
    duplicates=ext.DepMap_ID.notna() & ext.DepMap_ID.duplicated(keep=False)
    ext=ext.loc[ext.DepMap_ID.notna() & ~duplicates].set_index("DepMap_ID")
    targets=set(ext.index)
    matched=[]
    rna_ids=[]
    with rna_path.open(newline="") as handle:
        header=next(csv.reader(handle))
    for part in pd.read_csv(rna_path, index_col=0, chunksize=128, dtype={h: np.float32 for h in header[1:]}):
        rna_ids.extend(part.index.tolist())
        matched.append(part.loc[part.index.isin(targets)])
    x=pd.concat(matched)
    x.columns=header[1:]
    extension_axis(x,"model IDs","DepMap RNA")
    if len(rna_ids)!=len(set(rna_ids)) or not meta.index.is_unique:
        raise ValueError("DepMap release has repeated Model IDs")
    # Independent identifiers need agreement. Unannotated Model IDs are held out of the usable cache.
    joins=x.index.intersection(ext.index,sort=False).intersection(meta.index,sort=False)
    x=x.loc[joins]
    y=ext.loc[joins,columns].astype(np.float32)
    info=meta.loc[joins]
    lookup=gene_index(network)
    entrez=defaultdict(set)
    for ensembl, row in network["genes"].items():
        for id_ in row["geneEntrezID"].split(";"):
            if id_.strip():
                entrez[id_.strip()].add(ensembl)
    symbols=[]
    for col in x.columns:
        match=CCLE_GENE.fullmatch(col)
        key,eid=(match[1],match[2]) if match else (col,"")
        a,b=lookup.get(stable_gene(key),set()),entrez.get(eid,set())
        hits=(a&b) if a and b else (a or b)
        symbols.append({"feature":col,"symbol":stable_gene(key),"entrez":eid,
                        "gem_ensembl":next(iter(hits)) if len(hits)==1 else ""})
    genes=pd.DataFrame(symbols)
    metabolites=assay_metabolites(y.columns,network,prefix="ccle/")
    samples=pd.DataFrame({"sample_id":[stable_id("ccle",i) for i in joins],"depmap_id":joins,
                          "ccle_id":ext.loc[joins,"CCLE_ID"].to_numpy(),"case":info["PatientID"].to_numpy(),
                          "study":"CCLE_2019+DepMap_24Q2","cancer":info["OncotreePrimaryDisease"].to_numpy(),
                          "lineage":info["OncotreeLineage"].to_numpy(),
                          "tissue_site":info["SampleCollectionSite"].to_numpy(),"cell_line":True,
                          "rna_unit":"log2_TPM_plus_1","metabolite_unit":"source_relative_LCMS_signal",
                          "platform":"targeted LC–MS; RNA sequencing"})
    save_assays(output,x,y,samples,genes,metabolites)
    return {"rna_models":len(rna_ids),"metabolomics_rows":len(ext)+int(duplicates.sum())+missing_id,
            "unique_assay_model_ids":len(ext),"measured_rows_without_id":missing_id,
            "duplicate_metabolomics_rows_excluded":int(duplicates.sum()),
            "paired_rna_metabolomics":len(targets & set(rna_ids)),"paired_with_model_metadata":len(joins),
            "known_unique_donors":int(samples.case.nunique()),"paired_missing_donor_id":int(samples.case.isna().sum()),
            "paired_duplicated_patient_rows":int((samples.case.notna()&samples.case.duplicated(keep=False)).sum()),
            "lineages":samples.lineage.value_counts().to_dict(),
            **assay_counts(x,y,genes,metabolites),
            "sources":{p.name:sha256(p) for p in (models_path,rna_path,met_path)}}


def camp_tutorial(path, network, output):
    output.mkdir(parents=True,exist_ok=False)
    base="new_dataset/"
    with ZipFile(path) as archive:
        book=pd.ExcelFile(io.BytesIO(archive.read(base+"NewDataset_Metabolomics.xlsx")))
        y=book.parse("data",index_col=0)
        student=book.parse("metanno")
        mapping=pd.read_csv(archive.open(base+"NewDataset_MasterMapping.csv"),dtype=str)
        x=pd.read_csv(archive.open(base+"NewDataset_GeneExpression_gene_symbol.csv"),index_col=0).T
    # The tutorial's matrix includes explicit assay annotations from the authors.
    extension_axis(x,"RNA IDs","CAMP tutorial")
    extension_axis(y,"metabolite IDs","CAMP tutorial")
    paired=mapping[mapping.RNAID.isin(x.index) & mapping.MetabID.isin(y.index)].copy()
    if paired.RNAID.duplicated().any() or paired.MetabID.duplicated().any():
        raise ValueError("Nonunique CAMP tutorial pair")
    native_sizes=len(x),len(y)
    x=x.loc[paired.RNAID].copy()
    y=y.loc[paired.MetabID].copy()
    x.index=y.index=paired.CommonID
    # Some identifier cells contain multiple accession strings. Conflicting IDs are retained as ambiguity.
    annotations={}
    for label, group in student.groupby("metabolite_name",dropna=True):
        annotations[label]={k:set().union(*(xref_terms(v,k) for v in group[g].dropna()))
                            for g,k in (("KEGG","metKEGGID"),("HMDB","metHMDBID"))}
    compounds=assay_metabolites(y.columns,network,annotations,"camp_tutorial/")
    lookup=gene_index(network)
    gene_rows=[]
    for g in x.columns:
        hits=lookup.get(stable_gene(g),set())
        gene_rows.append({"feature":g,"symbol":stable_gene(g),"gem_ensembl":next(iter(hits)) if len(hits)==1 else ""})
    genes=pd.DataFrame(gene_rows)
    samples=paired.assign(sample_id=[stable_id("camp_tutorial",x) for x in paired.CommonID],
                          study="CAMP_NewDataset",cancer=paired.Histology,tissue=paired.TN,
                          cell_line=False,rna_unit="tutorial_scale_unverified",
                          metabolite_unit="relative_signal",platform="tutorial platform as provided")
    samples=samples[["sample_id","study","cancer","tissue","cell_line","rna_unit","metabolite_unit",
                     "platform","CommonID","RNAID","MetabID"]]
    save_assays(output,x,y,samples,genes,compounds)
    return {"rna_samples":native_sizes[0],"measured_metabolomics_rows":native_sizes[1],"paired":len(paired),
            "cases_confirmed":None,"provided_annotation_names":len(annotations),
            **assay_counts(x,y,genes,compounds),"source_sha256":sha256(path)}


def audit_extensions(source, processed, output):
    output.mkdir(parents=True,exist_ok=False)
    network=json.loads((processed/"network_registry.json").read_text())
    summary={}
    camp_path=source/"camp/supplementary_dataset_v0.3.4.zip"
    if camp_path.is_file():
        summary["camp_tutorial"]=camp_tutorial(camp_path,network,output/"camp_tutorial")
    ccle_path=source/"ccle"
    ccle_assets=("Model.csv","OmicsExpressionProteinCodingGenesTPMLogp1.csv","CCLE_metabolomics_20190502.csv")
    if all((ccle_path/f).is_file() for f in ccle_assets):
        summary["ccle"]=ccle(ccle_path,network,output/"ccle")
    camp_archive=source/"camp/pancancer_metabolomics_v.0.3.4.tar.gz"
    if camp_archive.is_file():
        summary["camp_atlas"]=camp_atlas(
            camp_archive,network,output/"camp_atlas",source.parent/"author/UnitedMet/data/MasterMapping_ccRCC.csv",
        )
    json_file(output/"inventory.json",summary)
    return summary


def declared_orientation(frame, expected):
    """Orient a workbook by exact documented sample IDs and refuse ambiguous layouts."""
    frame.index = frame.index.map(str)
    frame.columns = frame.columns.map(str)
    rows = len(set(frame.index) & expected)
    cols = len(set(frame.columns) & expected)
    if rows == cols:
        raise ValueError("Cannot distinguish CAMP sample and metabolite axes")
    return frame if rows > cols else frame.T


def release_members(archive, dest):
    import shutil
    import tarfile

    dest.mkdir()
    prefix = "pancancer_metabolomics/data/"
    master = "MasterMapping_MetImmune_03_16_2022_release.csv"
    found={}
    with tarfile.open(archive,mode="r|gz") as bundle:
        for member in bundle:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            relative=member.name.removeprefix(prefix)
            parts=Path(relative).parts
            if relative!=master and not (
                len(parts)==2 and
                ((parts[0]=="transcriptomics_processed" and relative.endswith(".csv")) or
                 (parts[0]=="metabolomics_processed" and relative.endswith(".xlsx")))
            ):
                continue
            path=dest/parts[-1]
            if path.name in found:
                raise ValueError("Repeated curated member in CAMP release")
            with bundle.extractfile(member) as stream, path.open("xb") as handle:
                shutil.copyfileobj(stream,handle)
            found[path.name]=path
    return found,master


def camp_expression(path):
    table=pd.read_csv(path,index_col=0)
    table.index=[stable_gene(str(g)) for g in table.index]
    table=table.loc[~table.index.duplicated(keep=False)].T
    extension_axis(table,"sample IDs","CAMP RNA")
    value=table.apply(pd.to_numeric,errors="raise").astype(np.float32)
    unit="TPM" if ".tpm." in path.name else "author_normalized_microarray_intensity"
    return value,unit


def camp_annot(book, features):
    raw=book.parse("metanno")
    feature_key=max((c for c in ("BIOCHEMICAL","H_name","metabolite_name","name") if c in raw),
                    key=lambda c:len(set(raw[c].dropna())&set(features)), default=None)
    if feature_key is None:
        return {}
    ref={}
    columns=((["H_KEGG","KEGG"],"metKEGGID"),(["H_HMDB","HMDB"],"metHMDBID"),
             (["H_ChEBI","ChEBI","CHEBI"],"metChEBIID"),(["INCHIKEY","InChIKey"],"InChIKey"))
    for name, group in raw.groupby(feature_key,dropna=True):
        ref[name]={kind:set().union(*(xref_terms(v,kind) for c in aliases if c in group for v in group[c].dropna()))
                   for aliases,kind in columns}
    return ref


def camp_atlas(archive, network, output, unitedmet_mapping):
    """Ingest the 15 original CAMP datasets from source data sheets and preserve assay boundaries."""
    output.mkdir(parents=True,exist_ok=False)
    files,master=release_members(archive,output/"source_members")
    mapping=pd.read_csv(files[master],dtype=str)
    if mapping.CommonID.duplicated().any():
        raise ValueError("CAMP canonical specimen IDs repeat")
    unitedmet=pd.read_csv(unitedmet_mapping,dtype=str)
    shared={k:sorted(set(mapping[k].dropna()) & set(unitedmet[k].dropna())) for k in ("MetabID","RNAID","CommonID")}
    known_overlap=set().union(*(set(mapping.loc[mapping[k].isin(values),"CommonID"])
                                 for k,values in shared.items()))
    lookup=gene_index(network)
    batch={}
    for name, rows in mapping.groupby("Dataset",sort=True):
        study_dir=output/name
        study_dir.mkdir()
        if rows.MetabFile.nunique()!=1 or rows.RNAFile.nunique()!=1:
            raise ValueError(f"CAMP study {name} needs an explicit multi-assay adapter")
        rna=files[rows.RNAFile.iat[0]]
        metab=files[rows.MetabFile.iat[0]]
        x,unit=camp_expression(rna)
        book=pd.ExcelFile(metab)
        y=declared_orientation(book.parse("data",index_col=0),set(rows.MetabID))
        y.columns=y.columns.map(str)
        duplicate_labels=y.columns[y.columns.duplicated(keep=False)].unique()
        y=y.loc[:,~y.columns.isin(duplicate_labels)]
        extension_axis(y,"sample IDs",name)
        paired=rows[rows.RNAID.isin(x.index) & rows.MetabID.isin(y.index)].copy()
        if paired.RNAID.duplicated().any() or paired.MetabID.duplicated().any():
            raise ValueError(f"CAMP paired modality IDs repeat in {name}")
        sizes=len(x),len(y)
        compounds=assay_metabolites(y.columns,network,camp_annot(book,y.columns),f"camp/{name}/")
        x=x.loc[paired.RNAID].copy()
        y=y.loc[paired.MetabID].apply(pd.to_numeric,errors="raise").astype(np.float32)
        x.index=y.index=paired.CommonID
        gene_rows=[]
        for gene in x.columns:
            candidates=lookup.get(gene,set())
            gene_rows.append({"feature":gene,"gem_ensembl":next(iter(candidates)) if len(candidates)==1 else ""})
        genes=pd.DataFrame(gene_rows)
        samples=paired.assign(sample_id=[stable_id("camp",v) for v in paired.CommonID],
                              study=name,cancer=paired.Histology,tissue=paired.TN,cell_line=False,rna_unit=unit,
                              metabolite_unit="author_data_sheet_relative_signal",platform="MS and source transcriptomics",
                              unitedmet_overlap=paired.CommonID.isin(known_overlap))
        save_assays(study_dir,x,y,samples,genes,compounds)
        batch[name]={"rna_rows":sizes[0],"metabolite_rows":sizes[1],"author_mapping_rows":len(rows),
                     "paired":len(paired),"tumor_pairs":int(paired.TN.eq("Tumor").sum()),
                     "normal_pairs":int(paired.TN.eq("Normal").sum()), "unmatched_mapping_rows":len(rows)-len(paired),
                     "rna_unit":unit,"duplicate_metabolite_labels_quarantined":len(duplicate_labels),
                     "unitedmet_exact_identifier_overlap":int(samples.unitedmet_overlap.sum()),
                     **assay_counts(x,y,genes,compounds),
                     "sources":{p.name:sha256(p) for p in (rna,metab)}}
    result={"release":"7874228", "source_sha256":sha256(archive), "mapping_sha256":sha256(files[master]),
            "workbook_sheet":"data", "author_mapping_rows":len(mapping),
            "paired":sum(v["paired"] for v in batch.values()),
            "studies":batch,"unitedmet_exact_overlap_count":len(known_overlap),
            "unitedmet_overlapping_identifier_counts":{k:len(v) for k,v in shared.items()}}
    return result
