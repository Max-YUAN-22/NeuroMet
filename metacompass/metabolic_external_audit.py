"""Audit paper-native axes and exposure using metadata only."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import re

from data_pipeline.download import file_digest
from metacompass.metabolic_gpr_mapping import name_key
from metacompass.v71_data import json_write

RENAL = {"CPTAC":"Met_CPTAC","CPTAC_val":"Met_CPTAC_val",
         "RC18":"RawData_RC18","RC20":"RawData_RC20"}
CAMP_RENAL = {"RC18":("ccRCC2","ccRCC3"),"RC20":("ccRCC4",)}
MODES = ("cohort","cohort_plus_targets")


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream,delimiter=delimiter))


def header(path):
    """Read one CSV record consisting exclusively of column names."""
    with path.open("rb", buffering=0) as f:
        line=f.readline()
    return next(csv.reader([line.decode("utf-8-sig")]))[1:]


def ids(row, names):
    out=set()
    for name in names:
        s=(row.get(name) or "").strip().lower()
        if s and s not in {"na","nan","none"}:
            out.add(s)
    return out


def unique_map(entries):
    return {k:next(iter(v)) for k,v in entries.items() if len(v)==1}


def resolved_donor(row):
    evidence = row["donor_evidence"].lower()
    return bool(row["donor"] and "conflict" not in evidence and "specimen ids only" not in evidence)


def renal_audit(renal, symbols, mapping, local):
    genes={}; targets={}; audit={}
    cptac_alias=("CommonID","RNAID","MetabID","case_uuid","secondary_rna_id")
    for cohort,suffix in RENAL.items():
        rna=renal/f"matched_tpm_{cohort}.csv"
        abundance=renal/f"matched_Harmonized_{suffix}.csv"
        genes[cohort]=set(header(rna))
        targets[cohort]=set(header(abundance))
        rr=[r for r in local if r["source"]=="UnitedMet" and r["study"]==cohort]
        donor_evidence=Counter(r["donor_evidence"] for r in rr)
        resolved=[r for r in rr if resolved_donor(r)]
        plot_names={name_key(t) for t in targets[cohort]}
        audit[cohort]={
            "author_rows_from_sample_manifest":len(rr), "rna_columns":len(genes[cohort]),
            "rna_gene_symbols_on_v1p2":len({symbols[g] for g in genes[cohort] if g in symbols}),
            "metabolic_columns":len(targets[cohort]),"resolved_donors":len({r["donor"] for r in resolved}),
            "rows_with_resolved_donor":len(resolved),"donor_evidence":dict(donor_evidence),
            "historical_v3_benchmark_rows":sum(bool(r["v3_unitedmet_actual"]) for r in rr),
            "metadata_hits_by_exposure":{
                k:sum(bool(r[k]) for r in rr) for k in ("v3_upstream","v6_upstream","existing_rna_cohorts","existing_donor_folds")},
            "project_named_chemistry_candidates":len(plot_names & mapping),
            "independently_verified_chemical_targets":None,
            "identity_reason":"Abundance headers provide names. Require linked chemical identifiers or source name plus formula before exact cross-study transfer.",
            "rna_header_sha256":file_digest_header(rna),
            "metabolite_header_sha256":file_digest_header(abundance),
        }
    rotations={}
    for query in RENAL:
        reference=[r for r in RENAL if r!=query]
        rotations[query]={"reference":reference,
            "query_name_columns_present_in_reference":len(targets[query]&set.union(*(targets[r] for r in reference))),
            "exact_rna_names_in_all_four":len(set.intersection(*genes.values()))}
    authors={}
    for a,b in combinations(RENAL,2):
        left=[r for r in local if r["source"]=="UnitedMet" and r["study"]==a]
        right=[r for r in local if r["source"]=="UnitedMet" and r["study"]==b]
        shared=sum(len(set.union(set(),*(ids(x,(k,)) for x in left)) &
                       set.union(set(),*(ids(x,(k,)) for x in right))) for k in cptac_alias)
        authors[f"{a}:{b}"]={"exact_alias_hits_by_field_sum":shared,
            "resolved_donor_key_overlap":len({r["donor"] for r in left if resolved_donor(r)} &
                                            {r["donor"] for r in right if resolved_donor(r)}),
            "shared_exact_target_header_names":len(targets[a]&targets[b])}
    return {"cohorts":audit,"rotation":rotations,"author_cross_cohort_identity_signals":authors}


def file_digest_header(path):
    import hashlib
    with path.open("rb", buffering=0) as f:
        return hashlib.sha256(f.readline()).hexdigest()


def gaze_audit(root, left, axes, chemistry):
    import anndata as ad
    import h5py

    art=root/"external/artifacts"
    phases={p:rows(art/f"{p}_manifest.csv") for p in ("phase1","phase2")}
    cohort_sets={}
    report={}
    manifest=json.loads((root/"release_manifest.json").read_text())
    for mode in MODES:
        main=root/"external/runs"/mode
        splits={p:json.loads((main/p/"sample_indices.json").read_text()) for p in phases}
        for phase, split in splits.items():
            groups={group:set(values) for group,values in split.items()}
            if any(a & b for a,b in combinations(groups.values(),2)):
                raise ValueError("GAZE author split indices overlap")
            by_index={int(r["camp_row_index"]):r for r in phases[phase]}
            dgroups={g:{(by_index[i].get("donor_id") or "").strip().lower()
                         for i in values}-{""} for g,values in groups.items()}
            cohort_sets[phase]={f"{a}:{b}":len(dgroups[a]&dgroups[b])
                                for a,b in combinations(dgroups,2)}
        ck=main/"phase2/best_model.pt"
        sha=file_digest(ck)
        if manifest["files"][str(ck.relative_to(root))]!=sha:
            raise ValueError("GAZE checkpoint SHA256 changed")
        report[mode]={"counts":{p:{k:len(v) for k,v in s.items()} for p,s in splits.items()},
                     "donor_overlaps":cohort_sets.copy(),"checkpoint_sha256":sha}
    with h5py.File(art/"camp_reanalysis.h5mu","r") as h5:
        rna=ad.io.read_elem(h5["mod/rna/var"])
        met=ad.io.read_elem(h5["mod/metabolomics/var"])
    keys={}
    for col in ("HMDB","KEGG"):
        keys[col]={str(x).strip().lower() for x in met[col].dropna()
                   if re.fullmatch(r"(?:HMDB\d+|C\d{5})",str(x),re.I)}
    shared={c:len(keys[c]&chemistry[c]) for c in keys}
    holdout={}
    for study,aliases in CAMP_RENAL.items():
        p=[x for x in phases["phase2"] if x["holdout_cohort"]==study]
        refs=[x for x in left if x["source"]=="UnitedMet" and x["study"]==study]
        met_names=("metabolomics_original_id","MetabID")
        rna_names=("rna_original_id","RNAID")
        met_ids=set().union(*(ids(row,("MetabID",)) for row in refs))
        rna_ids=set().union(*(ids(row,("RNAID",)) for row in refs))
        holdout[study]={"author_rows":len(p),"author_source_datasets":sorted({row["Dataset"] for row in p}),
            "project_camp_aliases":list(aliases),"matched_metabolomics_ids":sum(bool(ids(row,met_names)&met_ids) for row in p),
            "matched_rna_ids":sum(bool(ids(row,rna_names)&rna_ids) for row in p)}
    return {"publisher_partitions":report,"holdout":holdout,"published_rna_axis":len(rna),
            "mapped_rna_genes_on_v1p2":len(set(rna["ensembl_gene_id"])&axes),
            "published_metabolite_axis":len(met),"shared_identifier_lower_bounds":shared,
            "target_overlap_note":"Axis metadata only; trained-target and eligible-observation coverage require evaluation approval.",
            "source_train_studies":dict(Counter(x["Dataset"] for x in phases["phase2"] if x["partition"]=="train"))}


def cells_audit(release, nci, ccle, nci_audit, nci_public):
    nci_links=rows(nci)
    profiles=rows(release/"registry/profiles.csv")
    project=defaultdict(set)
    for r in profiles:
        project[r["donor_sha256"]].add(r["split"])
    exact=Counter()
    for r in nci_links:
        ro=project.get(str(r["donor"]),set())
        for k in ro:
            exact[k]+=1
    source_keys={r["cell_line"].strip().casefold() for r in rows(nci_public/"pData.csv")}
    project_keys=defaultdict(list)
    for r in nci_links:
        project_keys[r["assay_sample"].strip().casefold()].append(r)
    source_links=[project_keys[k][0] for k in source_keys if len(project_keys[k])==1]
    resolved_roles={"shared_with_prior_fitting_donor","protected","not_seen_in_frozen_rna_registry"}
    role_count=Counter(r["rna_role"] for r in source_links if r["rrid"] and r["rna_role"] in resolved_roles)
    cc=json.loads(ccle.read_text()); nc=json.loads(nci_audit.read_text())
    nc=nc.get("studies",{}).get("nci_metabolon",nc)
    nci_mask=nc.get("mask_scope") or nc["replicate_qc"]["mask_scope"]
    return {"nci60":{
        "available_crosswalk_rows":len(nci_links),"row_roles_from_cellosaurus_depmap_audit":dict(Counter(r["rna_role"] for r in nci_links)),
        "exact_hash_role_matches_if_same_representation":dict(exact),
        "crosswalk_sha256":file_digest(nci),
        "mathe_source_cell_line_axis":len(source_keys),
        "mathe_metabolite_annotation_rows":len(rows(nci_public/"fData.metab.csv")),
        "mathe_unique_exact_source_alias_joins":len(source_links),
        "mathe_joins_with_rrid_and_exposure_role":dict(role_count),
        "mathe_unresolved_certified_joins":len(source_keys)-sum(role_count.values()),
        "mathe_source_metadata_sha256":file_digest(nci_public/"pData.csv"),
        "mask_state":nci_mask,"release_tier":"quarantined for primary scoring"},
        "ccle":{"source_shape":cc["source_shape"],"source_training_permission":cc["source_training_permission"],
                "source_admitted_to_fit":cc["source_admitted_to_fit"],
                "original_mask_audit_observed":cc["source_measured_values"],
                "original_mask_audit_missing":cc["source_missing_values"],
                "known_reserved_lung_donors":sum(r["split"]=="reserved_external" for r in profiles),
                "note":"Dataset/source-level prior exposure via DepMap RNA, dependency and auxiliary assays. Exact paper-specific model row IDs must be intersected before any independent claim."}}


def run(release, mapping, renal, gaze, nci, ccle, nci_audit, nci_public, out):
    m=json.loads(mapping.read_text())
    donors=rows(release/"evidence/camp_unitedmet_exposure.private.tsv","\t")
    vocab=defaultdict(set)
    for r in rows(release/"registry/bulkformer_genes.csv"):
        if r["ensembl_gene"] in m["gene_axis"]:
            vocab[r["symbol"]].add(r["ensembl_gene"])
    all_mapped=[r for panel in m["panels"].values() for r in panel if r["parent"]]
    names={name_key(r[k]) for r in all_mapped for k in ("standardized_name","original_name") if r[k]}
    chem={k:{v.strip().lower() for r in all_mapped
             for text in r["canonical_xrefs"].get(field,[]) for v in re.split(r"[;,|]",text)}
          for k,field in (("HMDB","metHMDBID"),("KEGG","metKEGGID"))}
    audit={"dataset":"v1.2 open core", "protected_assay_values_parsed":0,
        "renal":renal_audit(renal,unique_map(vocab),names,donors),
        "gaze":gaze_audit(gaze,donors,set(m["gene_axis"]),chem),
        "cell_lines":cells_audit(release,nci,ccle,nci_audit,nci_public),
        "scope_sha256":m["scope_sha256"],"frozen_chemistry_sha256":file_digest(mapping),
        "protected_registries":{path:file_digest(release/path) for path in
            ("registry/protected_donors.csv","evidence/camp_unitedmet_protection.private.tsv")},
        "source_sha256":file_digest(Path(__file__))}
    out.parent.mkdir(parents=True,exist_ok=True)
    json_write(out,audit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("release","mapping","renal","gaze","nci","ccle","nci-audit","nci-public","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    run(**vars(p.parse_args()))


if __name__=="__main__":
    main()
