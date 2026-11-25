"""Build an RNA-only pretraining corpus with benchmark-wide study exclusion."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.human_gem import stable_gene
from data_pipeline.metabolic_v3 import case_id, json_file
from data_pipeline.research import patient_id, read_tcga, registry_at, study_eligible
from data_pipeline.stage_b import read_matrix
from metacompass.foundation import fit_rna
from metacompass.structured_tcga import DISEASE

BLOCKED_DISEASES = {"KIRC", "KICH", "KIRP", "GBM", "LGG"}
BLOCKED_STUDIES = {"PDC000127", "PDC000204", "PDC000446", "PDC000439"}
VALID_DOMAINS = {"TCGA-LUSC", "PDC000120"}


def normalization_id(value):
    return case_id(patient_id(str(value).strip().upper()))


def axis(root, network):
    registry, _ = registry_at(root)
    links = defaultdict(set)
    for ens, anno in network["genes"].items():
        for symbol in anno["geneSymbols"].split(";"):
            if symbol.strip():
                links[stable_gene(symbol)].add(ens)
    for symbol, ens in registry["ensembl"].items():
        links[stable_gene(symbol)].add(ens.split(".")[0])
    by_ens = defaultdict(list)
    for symbol, options in links.items():
        if len(options) == 1:
            by_ens[next(iter(options))].append(symbol)
    gene_map = {ens: sorted(s, key=lambda x: (x not in links, len(x), x))[0] for ens,s in by_ens.items()}
    return {symbol: ens for ens,symbol in gene_map.items()}


def panels(data):
    rows = pd.read_csv(data/"processed/sample_registry.local.csv")
    reserved = pd.read_csv(data/"converted_extensions/camp_atlas/GBM/sample_registry.local.csv")
    forbidden = set()
    for frame in (rows,reserved):
        for key in ("case","RNAID","MetabID","CommonID"):
            if key in frame:
                forbidden.update(normalization_id(s) for s in frame[key].dropna())
    return rows, reserved, forbidden


def fingerprint(values):
    return hashlib.sha256(np.ascontiguousarray(np.nan_to_num(values,nan=-1),dtype=np.float32).tobytes()).digest()


def prepare(root, data, raw, output):
    output.mkdir(parents=True,exist_ok=False)
    graph_path = data/"processed/network_registry.json"
    graph = json.loads(graph_path.read_text())
    genes = axis(root,graph)
    keys = sorted(genes)
    source_ids, reserve_ids, excluded = panels(data)
    studies = study_eligible(root,raw)
    kept, blocked_studies = [], {}
    for name, study in studies.items():
        cancer = study.report["cancer"].upper()
        if name in BLOCKED_STUDIES or any(x in cancer for x in ("RCC","KIR","KIDNEY","RENAL","GBM","GLIO")):
            blocked_studies[name] = cancer
            for case, uuid in study.identities.items():
                excluded.add(normalization_id(case))
        elif study.patients:
            kept.append(name)
    blocked_uuids = {s[0] for n in blocked_studies for s in studies[n].identities.values()}
    pairs, identifiers, labels, sources, used_uuid = [],[],[],{},set()
    with ZipFile(raw/"Transcriptome.zip") as archive:
        for name in sorted(kept):
            study=studies[name]
            member=study.report["rna"]["source_member"]
            frame, information=read_matrix(archive,member,protein=False)
            good=[]
            for name_ in study.patients:
                canonical=normalization_id(name_)
                uuid=study.identities[name_][0]
                if canonical in excluded or uuid in blocked_uuids or uuid in used_uuid:
                    continue
                used_uuid.add(uuid)
                excluded.add(canonical)
                good.append(name_)
            if good:
                pairs.append(frame.reindex(index=keys,columns=good).T.to_numpy(np.float32))
                identifiers.extend(normalization_id(x) for x in good)
                labels.extend([name]*len(good))
                sources[name]=information["sha256"]
    phenotype=raw/"tcga_pancan_phenotype.tsv.gz"
    disease=pd.read_csv(phenotype,sep="\t").set_index("sample")["_primary_disease"].map(DISEASE)
    labels_by_case={normalization_id(x): c for x,c in disease.items() if isinstance(c,str)}
    excluded.update(case for case,c in labels_by_case.items() if c in BLOCKED_DISEASES)
    x, tcga_ids, tcga_info=read_tcga(raw/"tcga_RSEM_gene_tpm.gz",{"genes":keys,"ensembl":genes},excluded)
    ix=np.array([i for i,s in enumerate(tcga_ids) if s in labels_by_case],dtype=int)
    pairs.append(x[ix])
    identifiers.extend(tcga_ids[i] for i in ix)
    labels.extend("TCGA-"+labels_by_case[tcga_ids[i]] for i in ix)
    x=np.concatenate(pairs)
    ids=np.asarray(identifiers)
    domains=np.asarray(labels)
    main=pd.read_csv(data/"processed/gene_registry.csv")
    rna=np.load(data/"processed/rna_tpm.npy",mmap_mode="r")
    overlap=sorted(set(keys)&set(main.gene))
    left=np.array([keys.index(g) for g in overlap])
    right=np.array([main.gene.tolist().index(g) for g in overlap])
    distribution={fingerprint(row) for row in rna[:,right]}
    reserve_path=data/"converted_extensions/camp_atlas/GBM"
    rg=pd.read_csv(reserve_path/"gene_registry.csv")
    common=sorted(set(overlap)&set(rg.feature))
    pos={v:i for i,v in enumerate(keys)}
    reserve_pos={v:i for i,v in enumerate(rg.feature)}
    rleft=[pos[g] for g in common]
    rright=[reserve_pos[g] for g in common]
    with np.load(reserve_path/"rna.local.npz") as archive:
        frozen={fingerprint(row) for row in archive["value"][:,rright]}
    duplicates=0
    held_matches=0
    accepted=[]
    seen=set(distribution)
    study_retained=Counter()
    for i,row in enumerate(x):
        mark=fingerprint(row[left])
        if mark in distribution or fingerprint(row[rleft]) in frozen:
            held_matches+=1
            continue
        if mark in seen or np.isfinite(row).mean()<.75:
            duplicates+=1
            continue
        seen.add(mark)
        accepted.append(i)
        study_retained[domains[i]]+=1
    x,ids,domains=x[accepted],ids[accepted],domains[accepted]
    if set(ids)&panels(data)[2] or len(set(ids))!=len(ids):
        raise ValueError("Pretraining ID overlap or duplicates")
    val=np.flatnonzero(np.isin(domains,sorted(VALID_DOMAINS)))
    fit=np.flatnonzero(~np.isin(domains,sorted(VALID_DOMAINS)))
    if len(val)<50 or len(fit)<500:
        raise ValueError("RNA pretraining split is incomplete")
    center,scale=fit_rna(x[fit])
    np.savez(output/"corpus.local.npz",rna=x,fit=fit,val=val,center=center.numpy(),scale=scale.numpy())
    private=output/"rna_split.local.csv"
    pd.DataFrame({"case":ids,"study":domains,"subset":np.where(np.isin(domains,sorted(VALID_DOMAINS)),"validation","train")}).to_csv(private,index=False)
    json_file(output/"rna_axis.json",{"genes":keys,"ensembl":genes})
    report={"fit":len(fit),"validation":len(val),"gene_count":len(keys),"study_counts":dict(study_retained),
            "blocked_diseases":sorted(BLOCKED_DISEASES),"blocked_studies":blocked_studies,
            "validation_domains":sorted(VALID_DOMAINS),"known_held_specimens":len(source_ids)+len(reserve_ids),
            "held_expression_duplicates_excluded":held_matches,"other_duplicates_or_low_coverage":duplicates,
            "unitedmet_rna_fingerprint_genes":len(overlap),"camp_gbm_rna_fingerprint_genes":len(common),
            "split_sha256":file_digest(private),"rna_sha256":file_digest(output/"corpus.local.npz"),
            "graph_sha256":file_digest(graph_path),"axis_sha256":file_digest(output/"rna_axis.json"),
            "sources":{"TCGA_Toil":tcga_info,"TCGA_phenotype":file_digest(phenotype),"CPTAC":sources},
            "limitation":"Exact identity and matched-profile checks cannot resolve undocumented aliases or assay transformations."}
    json_file(output/"source.json",report)
    print("RNA-only corpus",len(fit),len(val),len(keys),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/v3"))
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    prepare(Path(__file__).resolve().parents[1],a.data,a.raw,a.output)
