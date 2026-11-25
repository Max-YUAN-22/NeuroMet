"""Audit official GAZE exposure and adapt its checkpoint on exact-identity SKCM targets."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_published_compare import aligned
from metacompass.metabolic_published_protocol import assessment, protocol, read_mapping, save_predictions
from metacompass.v71_data import json_write

ID_FIELDS = ("donor_id", "CommonID", "rna_original_id", "RNAID", "metabolomics_original_id", "MetabID")
TCGA = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.IGNORECASE)


def aliases(value):
    """Preserve string identity and explicitly trace shared TCGA case barcodes."""
    s = str(value or "").strip().lower()
    if not s or s in ("nan", "na", "none"):
        return set()
    ids = {s} if len(s) >= 4 else set()
    ids.update(v.lower() for v in TCGA.findall(s))
    if ":" in s:
        suffix = s.split(":", 1)[1]
        if len(suffix) >= 4 and not suffix.isnumeric():
            ids.add(suffix)
    return ids


def overlap(root, release, panels):
    art = root/"external/artifacts"
    public = {}
    for phase in ("phase1", "phase2"):
        with (art/f"{phase}_manifest.csv").open(newline="") as stream:
            public[phase] = list(csv.DictReader(stream))
    exposure = public["phase2"]
    in_train = [r for r in exposure if r["partition"] == "train"]
    selection = [r for r in public["phase1"] if r["partition"] == "validation"]
    exposed = in_train + selection
    indices = defaultdict(set)
    for i, r in enumerate(exposed):
        for key in ID_FIELDS:
            for alias in aliases(r.get(key)):
                indices[alias].add(i)
    ledgers = ("raw_aliases.private.csv", "new_source_links.private.csv", "v1.1_source_links.private.csv",
               "v1_source_links.private.csv")
    own = defaultdict(set)
    for ledger in ledgers:
        path = release/"registry"/ledger
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                key = r.get("row") or r.get("rna_row")
                if key is None or key == "":
                    continue
                own[int(key)].update(aliases(r.get("profile_id")) | aliases(r.get("canonical_donor")))
    collisions = {row: set().union(*(indices[i] for i in ids if i in indices)) for row, ids in own.items()}
    local_crosswalk = release/"evidence/camp_unitedmet_exposure.private.tsv"
    crosswalk = defaultdict(set)
    if local_crosswalk.is_file():
        with local_crosswalk.open(newline="") as stream:
            for r in csv.DictReader(stream, delimiter="\t"):
                sample = aliases(r.get("sample_id"))
                source_keys = set().union(*(aliases(r.get(k)) for k in ("CommonID", "RNAID", "MetabID")))
                matches = {i for key in source_keys for i in indices[key]
                           if exposed[i]["Dataset"].lower() == r.get("study", "").lower()}
                for s in sample:
                    crosswalk[s].update(matches)
    crosswalk_hits = {row: set().union(*(crosswalk[s] for s in ids if s in crosswalk)) for row, ids in own.items()}
    for row, hit in crosswalk_hits.items():
        collisions[row].update(hit)
    summary = {}
    for p in panels:
        summary[p.name] = {
            "fit_donors": len(set(p.fit_donors)),
            "aliased_donors": len({str(d) for row, d in zip(p.fit_rows, p.fit_donors) if own[int(row)]}),
            "possibly_exposed_donors": len({str(d) for row, d in zip(p.fit_rows, p.fit_donors)
                                           if collisions.get(int(row))}),
            "same_study_crosswalk_donors": len({str(d) for row, d in zip(p.fit_rows, p.fit_donors)
                                                if crosswalk_hits.get(int(row))}),
            "matched_public_cohorts": sorted({exposed[i]["Dataset"] for row in p.fit_rows
                                             for i in collisions.get(int(row), ())}),
        }
    with (release/"registry/profiles.csv").open(newline="") as stream:
        profiles = {int(r["row"]):r for r in csv.DictReader(stream)}
    observed = [p for row, p in profiles.items() if collisions.get(row)]
    same_study = {k: sorted({r["MetabFile"] for r in in_train if r["Dataset"] == k})
                  for k in ("DLBCL", "GBM", "BRCA1", "BRCA2")}
    return {"train_samples": len(in_train), "selection_samples": len(selection),
            "official_train_cohorts": dict(Counter(r["Dataset"] for r in in_train)),
            "matched_any_release_donors": len({r["donor_sha256"] for r in observed}),
            "matched_profile_roles": dict(Counter(r["split"] for r in observed)),
            "shared_source_risk": {"DLBCL": "same CAMP cohort; project pseudonyms require source crosswalk",
                                   "GBM": "official exposure; project GBM protected regardless of alias counts",
                                   "FUSCC": "different published source from CAMP BRCA1 and BRCA2; no exact alias hit; not used for replay",
                                   "SKCM": "no official melanoma cohort and no matched release aliases"},
            "author_workbooks_for_source_review": same_study,
            "author_rna_inputs_for_source_review": {
                k: sorted({r["RNAFile"] for r in in_train if r["Dataset"] == k}) for k in same_study},
            "by_panel": summary,
            "identifier_policy": "Exact aliases, TCGA cases and frozen same-study CAMP sample crosswalk. Collisions exclude inference.",
            "local_crosswalk_sha256": file_digest(local_crosswalk) if local_crosswalk.is_file() else None,
            "manifest_sha256": {phase:file_digest(art/f"{phase}_manifest.csv") for phase in public}}, collisions


def xrefs(values):
    return {x.strip().casefold() for s in values if s for x in re.split(r"[;,|]", str(s)) if x.strip()}


def annotate(dataset, rows, seen_nodes):
    lookup = defaultdict(set)
    for i in dataset.metabolite_indices:
        if i not in seen_nodes:
            continue
        for sep, attr in (("metHMDBID", "hmdb_ids"), ("metKEGGID", "kegg_ids")):
            for name in xrefs([getattr(dataset.graph, attr)[i]]):
                lookup[sep, name].add(i)
    result = {}
    for j, row in enumerate(rows):
        hits = [lookup[k, name] for k in ("metHMDBID", "metKEGGID")
                for name in xrefs(row["canonical_xrefs"].get(k, [])) if lookup[k, name]]
        support = set.intersection(*hits) if hits else set()
        if len(support) == 1:
            result[j] = next(iter(support))
    return result


def inference(root, release, panels, mapping, collisions, out):
    import anndata as ad
    import h5py
    import mudata as md
    import pandas as pd
    import torch

    art = root / "external/artifacts"
    run = root / "external/runs/cohort/phase2"
    sys.path.insert(0, str(root/"experiments/multihop_main/code"))
    from src.config import ExperimentConfig
    from src.data.dataset_smiles import FiLMDatasetWithSMILES
    from src.models.factory import create_model

    torch.set_num_threads(4)
    # Only the author train and validation split indices define model exposure.
    official_obs = json.loads((run/"sample_indices.json").read_text())["train"]
    train_rows = np.sort(official_obs)
    if len(train_rows) != 615 or len(set(train_rows)) != 615:
        raise ValueError("Unexpected official training support")
    # CPTAC-SKCM profiles use frozen log2(TPM+1). Restore TPM because the
    # frozen author dataset feeds its expression scale directly to the model.
    qualified = [p for p in panels if p.name.startswith(("PDC000739_", "PDC000740_"))]
    if not qualified or any(collisions.get(int(row)) for p in qualified for row in p.fit_rows):
        raise ValueError("SKCM RNA overlaps the official training or selection identifiers")
    unique = np.unique(np.concatenate([p.fit_rows for p in qualified]))
    input_manifest = json.loads((release/"prepared/manifest.json").read_text())
    genes = input_manifest["bulk_axis"]
    lookup = {g: j for j, g in enumerate(genes)}
    with h5py.File(art/"camp_reanalysis.h5mu", "r") as official:
        rna_vars = ad.io.read_elem(official["mod/rna/var"])
        met_vars = ad.io.read_elem(official["mod/metabolomics/var"])
        seen_cols = np.isfinite(official["mod/metabolomics/X"][train_rows]).sum(0) >= 8
    author_genes = list(rna_vars["ensembl_gene_id"])
    keep = [j for j, g in enumerate(author_genes) if g in lookup]
    matrix = np.load(release/"prepared/bulk.npy", mmap_mode="r")[np.ix_(unique,
                            [lookup[author_genes[j]] for j in keep])]
    if np.nanmin(matrix) < -.00001 or np.nanmax(matrix) > 25:
        raise ValueError("SKCM input scale does not match log2(TPM+1)")
    expression = np.exp2(matrix) - 1
    # Preserve the author's missing-value path. No held-out outcomes are read by the model.
    obs = pd.DataFrame(index=[str(i) for i in range(len(unique))])
    bundle = md.MuData({"rna":ad.AnnData(expression, obs=obs, var=rna_vars.iloc[keep].copy()),
                         "metabolomics":ad.AnnData(np.full((len(unique),len(met_vars)),np.nan,np.float32),
                                                  obs=obs, var=met_vars)})
    query_path = out/"query-input.private.h5mu"
    bundle.write_h5mu(query_path)
    dataset = FiLMDatasetWithSMILES(str(query_path),str(art/"graph.pt"),str(art/"gene_mapping.json"),
                                    device=torch.device("cpu"))
    seen_nodes = set(np.asarray(dataset.feature_nodes)[seen_cols])
    cfg = ExperimentConfig.from_dict(json.loads((run/"experiment_config.json").read_text()))
    net = create_model(cfg.model, embedding_dim=dataset.embedding_dim,gene_dim=dataset.gene_dim,
                         smiles_dim=dataset.smiles_dim)
    net.load_state_dict(torch.load(run/"best_model.pt",map_location="cpu",weights_only=True),strict=True)
    net.eval()
    nodes = {p.name: annotate(dataset, mapping[p.name], seen_nodes) for p in qualified}
    keep_nodes = sorted({v for mapping in nodes.values() for v in mapping.values()})
    if not keep_nodes:
        return {}, {"decision":"No unambiguous official train-seen targets match the known SKCM coordinates",
                    "available_rna_genes":len(keep),"official_rna_genes":len(author_genes)}
    with torch.inference_mode():
        values = []
        for idx in range(len(unique)):
            sample = dataset[idx]
            if sample.mask.any():
                raise ValueError("GAZE received a target label")
            y = net(sample, compute_physics=False)[0].reshape(-1)[keep_nodes].cpu().numpy()
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite official GAZE prediction")
            values.append(y)
    values = np.array(values)
    predictions = {}
    for p in qualified:
        estimates = np.full(p.y_fit.shape, np.nan, np.float32)
        for key, node in nodes[p.name].items():
            estimates[:,key] = values[np.searchsorted(unique,p.fit_rows),keep_nodes.index(node)]
        predictions[p.name] = estimates
    query_path.unlink()
    return predictions, {
        "model": "official external cohort checkpoint; adapted RNA input, no refitting",
        "gene_input": "inverse log2(TPM+1) on frozen SKCM expression; author graph and frozen training weights",
        "official_checkpoint_sha256":file_digest(run/"best_model.pt"),
        "official_config_sha256":file_digest(run/"experiment_config.json"),
        "graph_sha256":file_digest(art/"graph.pt"),"aliases_only_nonoverlap": True,
        "available_rna_genes":len(keep),"official_rna_genes":len(author_genes),
        "skcm_query_profiles":len(unique),"matched_nodes_by_target": {
            p.name:{str(int(p.targets[j])):node for j,node in nodes[p.name].items()} for p in qualified},
    }


def run(root, release, scope, mapping, ridge, out, audit_only):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    contract, panels, folds = protocol(release, scope)
    chemistry = read_mapping(mapping, scope)["panels"]
    evidence, collisions = overlap(root, release, panels)
    json_write(out/"overlap.json", evidence)
    print(evidence, flush=True)
    if audit_only:
        return
    estimates, receipt = inference(root, release, panels, chemistry, collisions, out)
    if estimates:
        pairs = {}
        for p in panels:
            control = aligned(ridge/f"{p.name}.npz", p, "ridge")
            pairs[p.name] = {"ridge":control, "gaze_frozen_adapted":estimates.get(p.name, np.full_like(control,np.nan))}
            save_predictions(out, p, pairs[p.name], folds)
        receipt["scores"] = assessment(contract, panels, pairs, chemistry)["methods"]["gaze_frozen_adapted"]
    json_write(out/"results.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","release","scope","mapping","ridge","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--audit-only",action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
