"""Join published BeatAML2 ex-vivo AUCs to exact, open GDC RNA aliquots."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_gdc import fetch
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write


STUDY = "https://biodev.github.io/BeatAML2/"
RELEASE = "https://github.com/biodev/beataml2.0_data/tree/v3.0"
AUC = "beataml_probit_curve_fits_v4_dbgap.txt"
MAP = "beataml_waves1to4_sample_mapping.xlsx"
COUNTS = "beataml_waves1to4_counts_dbgap.txt"


def verify_lfs(root, name):
    metadata = (root / f"{name}.git-metadata").read_text().splitlines()
    if len(metadata) != 3 or not metadata[0].startswith("version https://git-lfs.github.com/"):
        raise ValueError(f"Missing actual LFS object verification metadata: {name}")
    digest = metadata[1].removeprefix("oid sha256:")
    size = int(metadata[2].removeprefix("size "))
    candidates = [root / name, root / (name+".partial")]
    for path in candidates:
        if path.exists() and path.stat().st_size == size and file_digest(path) == digest:
            return path
    raise ValueError(f"No complete, verified author matrix: {name}")


def select(root, registry):
    curve, mapping, counts = (verify_lfs(root, name) for name in (AUC, MAP, COUNTS))
    labels = pd.read_csv(curve, sep="\t", dtype={"dbgap_subject_id":str, "dbgap_rnaseq_sample":str})
    metadata = pd.read_excel(mapping, sheet_name="sample_map", dtype=str)
    columns = pd.read_csv(counts, sep="\t", nrows=0).columns
    subject = metadata[["dbgap_subject_id","dbgap_rnaseq_sample"]].dropna().drop_duplicates()
    bad = subject.dbgap_rnaseq_sample.duplicated(keep=False)
    subject = subject.loc[~bad].set_index("dbgap_rnaseq_sample").dbgap_subject_id
    labels = labels.loc[labels.type.eq("single-agent") & labels.paper_inclusion.eq(True) & labels.converged.eq(True)
                        & labels.auc.notna() & labels.dbgap_rnaseq_sample.notna()].copy()
    labels = labels.loc[labels.dbgap_rnaseq_sample.isin(columns) & labels.dbgap_rnaseq_sample.map(subject).eq(labels.dbgap_subject_id)]
    duplicate = labels.duplicated(["dbgap_rnaseq_sample","inhibitor"],keep=False)
    labels = labels.loc[~duplicate]
    source = json.loads((root / "beataml_gdc_manifest.json").read_text())["data"]
    if source["pagination"]["total"] != len(source["hits"]):
        raise ValueError("The GDC file index is incomplete")
    files = defaultdict(list)
    for obj in source["hits"]:
        if len(obj.get("cases", [])) != 1 or len(obj.get("associated_entities", [])) != 1:
            continue
        a = obj["associated_entities"][0]
        id_ = a["entity_submitter_id"].removeprefix("aq-")
        if a["entity_type"] == "aliquot" and obj["cases"][0]["submitter_id"] == subject.get(id_):
            files[id_].append(obj)
    guard = set(pd.read_csv(registry / "protected_donors.csv").donor_sha256)
    matched = {i:f[0] for i,f in files.items() if len(f)==1 and i in set(labels.dbgap_rnaseq_sample)
               and key(f"beataml/dbgap/{subject.loc[i]}") not in guard}
    y = labels.pivot(index="dbgap_rnaseq_sample", columns="inhibitor", values="auc")
    return y, subject, matched, {"author_eligible_profiles":len(y),
                                "author_eligible_donors":int(subject.loc[y.index].nunique()),
                                "finite_author_AUC":int(np.isfinite(y).sum().sum()),
                                "ambiguous_duplicated_labels_omitted":int(duplicate.sum()),
                                "GDC_open_file_index":len(source["hits"]),
                                "GDC_exact_unique_aliquot_profiles": len(matched),
                                "author_source_sha256": {i:file_digest(f) for i,f in ((AUC,curve),(MAP,mapping),(COUNTS,counts))}}


def prepare(root, registry, output, workers=12, download=False):
    os.umask(0o077)
    y, donors, match, receipt = select(root,registry)
    output.mkdir(parents=True,exist_ok=True)
    assets = root / "gdc_rna"
    assets.mkdir(exist_ok=True)
    json_write(output / "beataml_discovery.json", receipt)
    if not match:
        return receipt
    def obtain(entry):
        sample, meta = entry
        id_ = meta["file_id"]
        obj = SimpleNamespace(gdc_file_id=id_, gdc_rna_url=f"https://api.gdc.cancer.gov/data/{id_}",
                              file_size=str(meta["file_size"]), md5sum=meta["md5sum"])
        path = assets / f"{id_}.tsv"
        if not download and not path.is_file():
            return sample,None,"not downloaded"
        try:
            return sample,fetch(obj,assets),None
        except Exception as exc:
            return sample,None,type(exc).__name__
    with ThreadPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(obtain,sorted(match.items())))
    axis = pd.read_csv(registry / "bulkformer_genes.csv").ensembl_gene.to_numpy(dtype=str)
    rna, labels, groups, profiles, source = [],[],[],[],{}
    for sample, path, error in verified:
        if error:
            continue
        data = pd.read_csv(path, sep="\t", skiprows=1, usecols=["gene_id","tpm_unstranded"])
        data["gene_id"] = data.gene_id.str.replace(r"\.\d+(?=_|$)", "", regex=True)
        vector = data.set_index("gene_id").tpm_unstranded.reindex(axis).to_numpy(np.float32)
        if np.isinf(vector).any() or np.nanmin(vector)<0 or np.isfinite(vector).mean()<.95:
            continue
        rna.append(vector)
        labels.append(y.loc[sample].to_numpy(np.float32))
        groups.append(f"beataml/dbgap/{donors.loc[sample]}")
        profiles.append(f"GDC:{match[sample]['file_id']}")
        source[match[sample]["file_id"]] = {"md5":match[sample]["md5sum"],"sha256":file_digest(path)}
    if rna:
        path = output / "BeatAML2_ex_vivo_AUC.npz"
        target_values = np.stack(labels)
        np.savez_compressed(path, rna=np.stack(rna), genes=axis, profiles=np.asarray(profiles),
                            donors=np.asarray(groups), features=y.columns.to_numpy(dtype=str), targets=target_values)
        details = {"profiles":len(rna),"donors":len(set(groups)),"observations":int(np.isfinite(target_values).sum())}
        json_write(path.with_suffix(".json"), {"stage":"A5","tier":"A","role":"fit","task":"drug",
                    "endpoint":"patient_specimen_ex_vivo_AUC","measured":True,"imputation":"none","rna_unit":"TPM",
                    "label_unit":"author dose-response curve area; single-agent, converged, study-inclusion values",
                    "license_evidence":{"processed_data": STUDY, "GDC_open":"https://gdc.cancer.gov/about-gdc/gdc-policies"},
                    "identity_evidence":"Unique exact dbGaP subject, published paper sample identifier, GDC RNA aliquot. "
                                        "Donor isolation is at source subject level; unrelated archive alias exposure remains unknown.",
                    "source":RELEASE, "packet_sha256":file_digest(path),**details})
        receipt.update(details)
    receipt["verified_GDC_assets"] = source
    receipt["download_state"] = dict(Counter(error for _,_,error in verified if error))
    json_write(output/"beataml_audit.json",receipt)
    print({k:v for k,v in receipt.items() if k!="verified_GDC_assets"})
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("root","registry","output"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--download",action="store_true")
    prepare(**vars(p.parse_args()))


if __name__=="__main__":
    main()
