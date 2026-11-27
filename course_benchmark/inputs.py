"""Read the archived prediction coordinates and construct the scoring panels."""
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import re

import numpy as np
import pandas as pd

from metacompass.metabolic_gaze_final import MODES, STUDIES, assessment_rows
from metacompass.metabolic_gpr_mapping import index_compounds, name_key
from metacompass.metabolic_program_compare import study_groups
from metacompass.metabolic_published_compare import aligned
from metacompass.metabolic_published_protocol import protocol, read_mapping
from metacompass.metabolic_unitedmet_native import (
    RENAL, SCOPES, cohort_packets, get_raw_assay, native_rows, reference_ranks,
)
from course_benchmark.metrics import Panel, collapse_donors

CLASSICAL = {
    "Ridge": ("published-benchmark/gpr-controlled", "ridge"),
    "Elastic Net": ("published-benchmark/classic-wide", "elastic_net"),
    "Random Forest": ("published-benchmark/forests", "random_forest"),
    "MetaRidge": ("round2-frozen-bulkformer-global", "episodic_mixture"),
    "GPR v1 Pathway": ("published-benchmark/gpr-controlled", "pathway"),
    "GPR v2 Hierarchical": ("external-paper-v2/internal-verified", "hierarchical"),
}
HEADS = "round2-followup-sicc/runs/target-heads"
NEURAL = {
    "ProgramHub Direct": (HEADS, "met", "absolute", (3019,)),
    "ProgramHub Multi-task": ("round2-followup-sicc/runs/diagnostics", "multi", "absolute", (3019,)),
    "ProgramHub + Ridge residual": (HEADS, "met", "family_fixed", (3019,)),
    "ProgramHub + selected residual": (HEADS, "met", "family_selected_family", (3019,)),
    "OmniPLE": ("published-benchmark/omniple", "met", "absolute", (3019,)),
    "ProgramHub Direct seed ensemble": (HEADS, "met", "absolute", (3019, 3027, 3041)),
}
RENAL_FIELDS = {
    "Ridge": "ridge", "UnitedMet": "unitedmet", "MetaRidge": "metaridge_rna",
    "GPR v1 Pathway": "v1_pathway", "GPR v2 Hierarchical": "hierarchical",
}
NATIVE = "paper-native-final"


def read_npz(path):
    with np.load(path, allow_pickle=False) as array:
        return dict(array)


def check_axes(saved, **expected):
    for key, value in expected.items():
        if not np.array_equal(saved[key], value):
            raise ValueError(f"Saved prediction has a different {key} coordinate")


def neural_forecasts(root, p, folds, regime, field, seeds):
    ensemble = []
    for seed in seeds:
        values = np.full(p.y_fit.shape, np.nan)
        for i, fold in enumerate(folds):
            held = fold[p.fit_rows]
            arms = []
            for arm in range(2):
                path = root / f"{i}:2:{seed}:{seed}:{regime}:metabolic-program-full/{arm}/residual/{p.name}.npz"
                saved = read_npz(path)
                check_axes(saved, rows=p.fit_rows[held], donor=p.fit_donors[held], targets=p.targets)
                if not np.array_equal(np.isfinite(saved["truth"]), np.isfinite(p.y_fit[held])):
                    raise ValueError(f"Saved observation mask differs in {path}")
                arms.append(saved[field])
            values[held] = np.mean(arms, axis=0)
        ensemble.append(values)
    return np.mean(ensemble, axis=0)


def internal(release, scope, root):
    contract, source_panels, folds = protocol(release, scope)
    mapping = read_mapping(root/"published-benchmark/mapping/mapping.json", scope)["panels"]
    studies = study_groups(contract, [p.name for p in source_panels])
    panels = []
    details = []
    for p in source_panels:
        axis = mapping[p.name]
        if list(p.targets) != [r["target"] for r in axis]:
            raise ValueError(f"Chemical map axis differs for {p.name}")
        fold_mask = np.stack([fold[p.fit_rows] for fold in folds])
        if not (fold_mask.sum(0)==1).all():
            raise ValueError("Each profile must belong to one outer test fold")
        which = fold_mask.argmax(0)
        pred = {}
        for name, (folder, field) in CLASSICAL.items():
            path = root/folder/f"{p.name}.npz"
            pred[name] = aligned(path, p, field)
            with np.load(path, allow_pickle=False) as saved:
                if "fold" in saved:
                    check_axes(saved, fold=which)
        for name, (folder, regime, field, seeds) in NEURAL.items():
            pred[name] = neural_forecasts(root/folder, p, folds, regime, field, seeds)
        task = "lipid" if contract["task_by_panel"][p.name] == "lipid" else "metabolite"
        panel = Panel(p.name, studies[p.name], task, p.fit_donors, p.targets,
                      np.array([r["strict_endpoint"] for r in axis]), p.y_fit, pred, assay_units=True)
        panels.append(panel)
        details.append({"panel": p.name, "study": panel.study, "task": task,
                        "profiles": len(p.fit_rows), "donors": len(set(p.fit_donors)),
                        "candidate_targets": len(axis), "finite_released_values": int(np.isfinite(p.y_fit).sum()),
                        "fit_rows_by_outer_fold": np.bincount(which, minlength=len(folds)).tolist(),
                        "imputation_status_by_target": dict(Counter(r["imputation_status"] for r in axis))})
    return panels, details


def renal(root, assays, author_map):
    native = root/NATIVE
    packets = cohort_packets(native/"renal-rna-final")
    source = pd.read_csv(author_map, usecols=["sub_dir", "RNAID", "MetabID"])
    aliases = {s:dict(zip(t.RNAID, t.MetabID, strict=True)) for s,t in source.groupby("sub_dir")}
    prior = json.loads((native/"renal-prior.json").read_text())
    parents = np.array([r["parent"] or "" for r in prior["targets"]])
    raw = {s:get_raw_assay(assays/f"matched_Harmonized_{suffix}.csv", packets[s], aliases[s])
           for s, suffix in RENAL.items()}
    views = defaultdict(list)
    details = []
    for scope in SCOPES:
        for study, packet in packets.items():
            take = native_rows(packets, study, scope)[study]
            saved = read_npz(native/"actual-run/predictions"/scope/study/"predictions.npz")
            mlp = read_npz(native/"course-mlp"/scope/study/"predictions.npz")
            expected = dict(sample=packet["sample"][take], donor=packet["donor"][take], targets=packet["target_axis"])
            check_axes(saved, **expected)
            check_axes(mlp, **expected)
            if prior["target_axis"] != saved["targets"].tolist():
                raise ValueError("Renal chemical identity axis differs")
            y = reference_ranks(raw[study][take])
            pred = {name:saved[key] for name,key in RENAL_FIELDS.items()}
            pred["Reference-only RNA MLP"] = mlp["mlp"]
            verified = (parents != "") & (study in STUDIES)
            resolved = saved["donor"] != ""
            panel = Panel(study, study, "metabolite", saved["sample"], saved["targets"], verified, y, pred)
            details.append({"scope":scope, "study":study, "specimens":len(y),
                            "resolved_specimens":int(resolved.sum()), "resolved_donors":len(set(saved["donor"][resolved])),
                            "assay_header_targets":int(packet["assay_header_member"].sum())})
            if scope == "paper_specimen":
                views[scope].append(panel)
                views["resolved_specimen"].append(subset(panel, resolved, saved["donor"][resolved]))
            else:
                views[scope].append(collapse_donors(replace(panel, donors=saved["donor"])))
    return views, details, raw, packets, source, parents


def subset(panel, rows, donors):
    return replace(panel, donors=donors, values=panel.values[rows],
                   predictions={m:z[rows] for m,z in panel.predictions.items()})


def normalized_id(group, value):
    token = str(value).strip().upper()
    if group == "hmdb" and re.fullmatch(r"HMDB[0-9]+", token):
        return f"HMDB{int(token[4:])}"
    if group == "kegg" and re.fullmatch(r"C[0-9]{5}", token):
        return token
    return None


def paired_targets(names, nodes, annotations, renal_names, parents, xrefs):
    index = defaultdict(list)
    for i, name in enumerate(renal_names):
        index[name_key(name)].append(i)
    normalized = defaultdict(set)
    for (group, value), identities in xrefs.items():
        normalized[group, normalized_id(group, value)].update(identities)
    out = []
    for col in np.flatnonzero(nodes >= 0):
        name = names[col]
        candidates = index[name_key(name)]
        if len(candidates) != 1 or name not in annotations.index:
            continue
        j = candidates[0]
        parent = parents[j]
        if not parent:
            continue
        record = annotations.loc[name]
        ids = [(group, normalized_id(group, record[group.upper()])) for group in ("hmdb", "kegg")]
        evidence = [normalized[group, value] for group, value in ids if value is not None]
        if evidence and set.intersection(*evidence) == {parent}:
            out.append((int(col), j, parent))
    counts = Counter(entry[2] for entry in out)
    return [(i,j,parent) for i,j,parent in out if counts[parent] == 1]


def gaze(root, release, gem, raw, packets, source, parents):
    import anndata
    import h5py

    native = root/NATIVE
    assets = release/"external/artifacts"
    manifest = pd.read_csv(assets/"phase2_manifest.csv", dtype={"camp_obs_id":str})
    external = manifest[manifest.holdout_cohort.isin(STUDIES)].sort_values("camp_row_index")
    row_ids = external.camp_row_index.to_numpy()
    study_ids = external.holdout_cohort.to_numpy()
    path = release/"experiments/multihop_main/inputs/assessment.npz"
    with np.load(path, allow_pickle=False) as assay:
        nodes, names = assay["nodes"], assay["features"]
        if not np.array_equal(assay["sample_ids"][row_ids], external.camp_obs_id):
            raise ValueError("GAZE evaluation specimen axis differs")
    with h5py.File(assets/"camp_reanalysis.h5mu") as h5:
        annotation = anndata.io.read_elem(h5["mod/metabolomics/var"])
    xrefs = index_compounds(json.loads(gem.read_text())["metabolites"])[1]
    target_axis = packets[STUDIES[0]]["target_axis"]
    targets = paired_targets(names, nodes, annotation, target_axis, parents, xrefs)
    heldout_nodes = set(json.loads((assets/"heldout_target_nodes.json").read_text()))
    common_columns = sorted(i for i, _, _ in targets)
    truths = assessment_rows(path, row_ids, columns=common_columns)
    truth_column = {col: i for i, col in enumerate(common_columns)}
    views = defaultdict(list)
    chemistry = []
    for mode in MODES:
        saved = read_npz(native/"gaze-blinded"/f"{mode}.npz")
        check_axes(saved, author_row=row_ids, study=study_ids)
        node_index = {n:i for i,n in enumerate(saved["graph_node"])}
        allowed = [(i,j,identifier) for i,j,identifier in targets if mode == "cohort" or nodes[i] in heldout_nodes]
        gaze_cols, renal_cols, mapped = zip(*allowed, strict=True)
        gaze_cols, renal_cols = list(gaze_cols), list(renal_cols)
        chemistry.extend({"mode":mode, "gaze_node":int(nodes[i]), "gaze_target":str(names[i]),
                          "unitedmet_target":str(target_axis[j]), "human_gem_parent":identifier}
                         for i,j,identifier in allowed)
        forecast_cols = [node_index[nodes[i]] for i in gaze_cols]
        for study in STUDIES:
            keep = study_ids == study
            requested = external.loc[keep]
            by_rna = {str(r.RNAID).casefold(): (r.RNAID, r.MetabID)
                      for r in source[source.sub_dir==study].itertuples(index=False)}
            linked = [by_rna[str(key).casefold()] for key in requested.rna_original_id]
            if [str(m).casefold() for _,m in linked] != requested.metabolomics_original_id.str.casefold().tolist():
                raise ValueError(f"GAZE and UnitedMet source metabolomics identifiers differ for {study}")
            renal_pred = read_npz(native/"actual-run/predictions/paper_specimen"/study/"predictions.npz")
            order = {key:i for i,key in enumerate(renal_pred["sample"])}
            take = [order[hashlib.sha256(rna.encode()).hexdigest()] for rna,_ in linked]
            if len(set(take)) != len(take) or len(take) != len(order):
                raise ValueError(f"GAZE bilateral specimen match is not one-to-one in {study}")
            y = reference_ranks(raw[study])[np.ix_(take, renal_cols)]
            y = np.where(np.isfinite(truths[np.ix_(keep,[truth_column[c] for c in gaze_cols])]), y, np.nan)
            forecasts = {m:renal_pred[RENAL_FIELDS[m]][np.ix_(take,renal_cols)]
                         for m in ("Ridge","MetaRidge","UnitedMet")}
            forecasts["GAZE frozen"] = saved["forecast"][np.ix_(keep,forecast_cols)]
            panel = Panel(study,study,"metabolite",renal_pred["sample"][take],target_axis[renal_cols],
                          np.ones(len(allowed),bool),y,forecasts)
            views[mode].append(panel)
            donor = renal_pred["donor"][take]
            resolved = donor != ""
            views[f"{mode}_resolved"].append(subset(panel,resolved,donor[resolved]))
    return views, chemistry
