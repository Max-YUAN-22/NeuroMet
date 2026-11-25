"""Freeze the observed legacy RNA identities, holdouts and source fingerprints locally."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from data_pipeline.proteome_audit import bio_cases
from data_pipeline.research import patient_id
from metacompass.v5_data import CAMP_EXTERNAL
from metacompass.v71_data import json_write
from metacompass.v8_optimization import internal_donor_mask
from metacompass.v8_upstream import CHECKPOINT, CODE_REVISION, WEIGHTS


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()


def csv_write(path, fields, rows):
    with path.open("w",newline="",encoding="utf8") as out:
        writer=csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def known_aliases(original):
    aliases=defaultdict(set)
    protected={}
    def record(source,profile,donor):
        aliases[key(f"{donor}/{profile}")].add((source,profile,donor))
    models=pd.read_csv(original/"data/v3/source/ccle/Model.csv",dtype=str).fillna("")
    for model,patient in zip(models.ModelID,models.PatientID,strict=True):
        donor=f"depmap/{patient}" if patient else f"unresolved/{model}"
        record("DepMap",model,donor)
    for patient in models.loc[models.OncotreeLineage.eq("Lung"), "PatientID"]:
        if patient:
            protected[key(f"depmap/{patient}")]="historical_CCLE_Lung"
    _,study_cases=bio_cases(original/"data/raw/cpgta_repo.zip")
    for study,cases in study_cases.items():
        for case in cases:
            donor="tumor/"+patient_id(case)
            record(study,donor,donor)
    camp=original/"data/v3/converted_extensions/camp_atlas"
    for file in sorted(camp.glob("*/sample_registry.local.csv")):
        frame=pd.read_csv(file,dtype=str).fillna("")
        for sample in frame.sample_id:
            record(file.parent.name,sample,"tumor/"+patient_id(sample))
    # The legacy source names FUSCC rows by their run metadata donor key.
    from metacompass.v6_corpus_fuscc import paired_runs
    from types import SimpleNamespace
    fuscc=paired_runs(SimpleNamespace(root=original/"data/v3"))
    for donor in fuscc.donor:
        sample=f"FUSCC:{donor}"
        record("FUSCC",sample,"tumor/"+patient_id(sample))
    lock=original/"artifacts/metabolic-v6/baselines/baseline_lock.json"
    history=json.loads(lock.read_text())["query_sample_ids"]
    for study,items in history.items():
        for sample in items:
            protected[key("tumor/"+patient_id(sample))]=f"historical_v6:{study}"
    for study in CAMP_EXTERNAL:
        path=camp/study/"sample_registry.local.csv"
        if path.is_file():
            for sample in pd.read_csv(path,usecols=["sample_id"],dtype=str).sample_id:
                protected[key("tumor/"+patient_id(sample))]=f"reserved_CAMP:{study}"
    return aliases,protected,lock


def freeze(original,prepared,assays,weights,tahoe,replogle,out,camp_crosswalk):
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True)
    old=json.loads((prepared/"manifest.json").read_text())
    aliases,protected,lock=known_aliases(original)
    audited = pd.read_csv(camp_crosswalk, sep="\t", dtype=str).fillna("")
    historical = set(CAMP_EXTERNAL) | {"GBM"}
    for row in audited.loc[audited.source.eq("CAMP") & audited.study.isin(historical)].itertuples(index=False):
        if row.donor and row.donor_evidence:
            protected[key(row.donor)] = f"historical_CAMP_crosswalk:{row.study}"
    with np.load(prepared/"split.npz",allow_pickle=False) as f:
        profile,donor,held=(f[n] for n in ("row","donor","held"))
    inner=internal_donor_mask(donor,held)
    profiles=[]
    matched=[]
    panels=[]
    reserved=old["held_protein_study"]+"__transfer"
    transfer=[]
    for name,panel in old["sources"].items():
        with np.load(prepared/f"{name}.npz",allow_pickle=False) as f:
            rows=f["rows"].copy()
            shape=f["targets"].shape
            finite=int(np.isfinite(f["targets"]).sum())
        if name==reserved:
            transfer.extend(rows.tolist())
            for r in rows:
                protected[str(donor[r])]=f"reserved_external:{name}"
        panels.append({"panel":name,"rows":len(rows),"targets":shape[1],"observations":finite})
        matched.extend({"panel":name,"rna_row":int(r),"profile_sha256":str(profile[r]),"donor_sha256":str(donor[r])} for r in rows)
    for path in sorted(assays.glob("*.npz")):
        with np.load(path,allow_pickle=False) as f:
            rows=f["rows"].copy()
            shape=f["targets"].shape
            finite=int(np.isfinite(f["targets"]).sum())
        panels.append({"panel":path.stem,"rows":len(rows),"targets":shape[1],"observations":finite})
        matched.extend({"panel":path.stem,"rna_row":int(r),"profile_sha256":str(profile[r]),"donor_sha256":str(donor[r])} for r in rows)
    source_index={r:[] for r in range(len(profile))}
    for row in matched:
        source_index[row["rna_row"]].append(row["panel"])
    transfer_set=set(transfer)
    raw_links=[]
    for r,(p,d) in enumerate(zip(profile,donor,strict=True)):
        split="reserved_external" if r in transfer_set else "outer_development" if held[r] else "inner_validation" if inner[r] else "fitting"
        found=aliases.get(p,set())
        resolved={(raw,don) for _,raw,don in found}
        profiles.append({"row":r,"profile_sha256":p,"donor_sha256":d,"split":split,
                         "protected_reason":protected.get(d,""),"identity_links":len(resolved),
                         "panels":";".join(source_index[r])})
        raw_links.extend({"row":r,"source":source,"profile_id":raw,"canonical_donor":don}
                         for source,raw,don in sorted(found))
    csv_write(out/"profiles.csv",profiles[0].keys(),profiles)
    csv_write(out/"raw_aliases.private.csv",("row","source","profile_id","canonical_donor"),raw_links)
    csv_write(out/"panel_rows.csv",matched[0].keys(),matched)
    csv_write(out/"protected_donors.csv",("donor_sha256","reason"),
              ({"donor_sha256":d,"reason":why} for d,why in sorted(protected.items())))
    release=json.loads((weights/"manifest.json").read_text())
    vocab=pd.read_csv(weights/"gene_vocab.csv",dtype=str)
    actual=file_digest(weights/"model.pt")
    if actual!=WEIGHTS or release["checkpoint"]["checkpoint_id"]!=CHECKPOINT or len(vocab)!=19973:
        raise ValueError("BulkFormer release differs from the active v8 contract")
    vocab.to_csv(out/"bulkformer_genes.csv",index=False)
    groups={}
    for split in sorted({r["split"] for r in profiles}):
        part=[p for p in profiles if p["split"]==split]
        groups[split]={"profiles":len(part),"donors":len({r["donor_sha256"] for r in part})}
    receipt={"legacy_manifest_sha256":file_digest(prepared/"manifest.json"),"legacy_split_sha256":file_digest(prepared/"split.npz"),
        "historical_lock_sha256":file_digest(lock),"audited_camp_crosswalk_sha256":file_digest(camp_crosswalk),"historical_scored_studies":sorted(json.loads(lock.read_text())["query_sample_ids"]),
        "reserved_study":reserved,"held_target_inventory":{"FUSCC_lipidomics":"legacy held target only, no new fitting labels"},
        "raw_identity_resolved_profiles":sum(r["identity_links"]==1 for r in profiles),
        "protected_donors":len(protected),"profiles":len(profile),"unique_donors":len(set(donor)),"splits":groups,
        "panels":panels,"bulkformer":{"checkpoint":CHECKPOINT,"epoch":release["checkpoint"]["epoch"],"sha256":actual,
          "revision":CODE_REVISION,"positions":len(vocab),"verified_local_path":str(weights/"model.pt")},
        "perturbation_inputs":[{"role":name,"sha256":file_digest(path)} for name,path in
           [("Tahoe14",tahoe),("Replogle_K562",replogle)]],
        "artifacts":{p.name:file_digest(p) for p in sorted(out.glob("*.csv"))}}
    json_write(out/"freeze.json",receipt)
    print({k:v for k,v in receipt.items() if k in {"profiles","unique_donors","protected_donors","splits","raw_identity_resolved_profiles"}})
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("original","prepared","assays","weights","tahoe","replogle","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--camp-crosswalk",type=Path,required=True)
    freeze(**vars(p.parse_args()))


if __name__=="__main__":
    main()
