"""Frozen input, donor partitions, and sampling for ProgramHub and OmniPLE."""

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF
import torch

from data_pipeline.download import file_digest
from metacompass.metabolic_formal_baselines import identity_labels
from metacompass.v71_train import scale_fit
from metacompass.v8_train import Study

METABOLIC = ("abundance", "lipid")
FAMILY = {"abundance": "metabolite", "lipid": "lipid", "protein": "protein",
          "phosphosite": "ptm", "rppa": "rppa", "drug": "drug", "dependency": "dependency"}
GROUP = {"abundance": "met", "lipid": "met", "protein": "protein", "phosphosite": "protein",
         "rppa": "rppa", "drug": "drug_dependency", "dependency": "drug_dependency"}
DESCRIPTOR_DIM = 80
MET_TAPE = ("abundance", "lipid", "abundance", "abundance", "lipid") * 2
AUX_TAPE = ("protein", "phosphosite", "drug", "dependency", "protein", "rppa",
            "protein", "phosphosite", "drug", "dependency")
MULTI_TAPE = tuple(item for pair in zip(MET_TAPE, AUX_TAPE, strict=True) for item in pair)
IDENTITY_BITS = {"reliable_compound_or_lipid_identity": 0, "explicitly_unknown_MS_features": 1,
                 "other_or_unresolved": 2, "putative_mass_only_features": 3}


def stable_seed(*values):
    return int.from_bytes(hashlib.sha256("/".join(map(str, values)).encode()).digest()[:8], "little")


def donor_partition(donor, parent_fit, arm):
    """The same donor assignment governs every omics panel and P0."""
    unique = np.unique(donor[parent_fit])
    # Predetermine inner donors via a global hash. Never stratify on labels.
    lookup = {d: stable_seed("performance-first-v1", d) % 10 for d in unique}
    assignment = np.array([lookup.get(d, -1) for d in donor])
    monitor = parent_fit & (assignment < 2)
    remaining = parent_fit & ~monitor
    if arm == "full":
        return remaining, monitor, np.zeros(len(donor), dtype=bool)
    parity = int(arm)
    support = remaining & (assignment % 2 == parity)
    return support, monitor, remaining & ~support


def nested_partition(donor, parent_fit, outer, arms, arm, partition_seed):
    """Use only original fitting donors; outer query assignment stays fixed across seeds."""
    if outer not in range(3) or arms not in (2, 3) or arm not in range(arms):
        raise ValueError("Invalid nested fold")
    unique = sorted(set(donor[parent_fit]), key=lambda d: stable_seed("round2-query", d))
    fold = {d: i % 3 for i, d in enumerate(unique)}
    query = parent_fit & np.array([fold.get(d, -1) == outer for d in donor])
    candidates = sorted({d for d in unique if fold[d] != outer},
                        key=lambda d: stable_seed("round2-calibration", outer, partition_seed, d))
    held = {d for i, d in enumerate(candidates) if i % arms == arm}
    calibration = parent_fit & np.isin(donor, list(held))
    support = parent_fit & ~(query | calibration)
    return support, query, calibration


def moments(x, rows):
    n = np.zeros(x.shape[1], np.int64)
    total = np.zeros(x.shape[1], np.float64)
    squares = np.zeros(x.shape[1], np.float64)
    for chunk in np.array_split(rows, max(1, (len(rows) + 127) // 128)):
        values = x[chunk]
        valid = np.isfinite(values)
        if np.isinf(values).any():
            raise ValueError("RNA observation is infinite")
        safe = np.where(valid, values, 0.)
        n += valid.sum(0)
        total += safe.sum(0, dtype=np.float64)
        squares += np.square(safe, dtype=np.float64).sum(0)
    mean = total / n.clip(1)
    sd = np.sqrt(np.maximum(squares / n.clip(1) - mean ** 2, 0.))
    return mean.astype(np.float32), np.where(sd > 1e-4, sd, 1.).astype(np.float32)


def programs(x, fit_rows, gem, components):
    n_genes = x.shape[1]
    groups = [np.unique(r[r >= 0]) for r in gem] if gem is not None else []
    represented = np.zeros(n_genes, dtype=bool)
    for g in groups:
        represented[g] = True
    remaining = np.flatnonzero(~represented)
    values = [np.ones(len(g), np.float32) for g in groups]
    if len(remaining):
        selected = np.sort(np.random.default_rng(3019).choice(fit_rows, min(512, len(fit_rows)),
                                                              replace=False))
        fit = np.ascontiguousarray(np.maximum(np.nan_to_num(x[np.ix_(selected, remaining)], nan=0.), 0.))
        if fit.any():
            nmf = NMF(n_components=min(components, len(selected), len(remaining)), init="nndsvda",
                      solver="mu", random_state=3019, max_iter=80, tol=.002)
            nmf.fit(fit)
            loadings = nmf.components_
            order = np.argsort(loadings, axis=0)[-min(2, len(loadings)):]
            admitted = np.zeros(len(remaining), bool)
            for i, weights in enumerate(loadings):
                keep = (order == i).any(0) & (weights > 1e-7)
                if keep.any():
                    groups.append(remaining[keep])
                    values.append((weights[keep] / weights[keep].mean()).astype(np.float32))
                    admitted |= keep
            remaining = remaining[~admitted]
    if len(remaining):
        groups.append(remaining)
        values.append(np.ones(len(remaining), np.float32))
    indices = np.concatenate(groups)
    rows = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    matrix = sparse.csr_matrix((np.concatenate(values), (rows, indices)),
                               shape=(len(groups), n_genes))
    if not np.all(matrix.getnnz(axis=0)):
        raise ValueError("At least one gene has no program")
    return matrix


def assay_annotations(release, label):
    path = release / "evidence" / f"{label}.features.tsv"
    if not path.is_file():
        return {}, None
    with path.open(newline="") as stream:
        records = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row.get("target_id") or row["feature"]
            if key in records:
                raise ValueError(f"Duplicate feature metadata in {label}")
            records[key] = row | json.loads(row.get("annotation") or "{}")
    return records, file_digest(path)


def finite_number(info, keys):
    for key in keys:
        try:
            value = float(info.get(key, ""))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value >= 0:
            return value, 1.
    return 0., 0.


def target_covariates(task, names, local, identity, program_edges, annotation=None):
    """Use frozen annotation fields with presence flags and leave absent chemistry unset."""
    out = np.zeros((len(names), DESCRIPTOR_DIM), dtype=np.float32)
    out[:, 4] = (local >= 0).sum(1) / max(1, local.shape[1])
    # Compress the known program incidence deterministically, not feature IDs.
    programs_by_gene = program_edges.tocsc()
    program_histograms = {}
    for row, anchors in enumerate(local):
        good = anchors[anchors >= 0]
        if len(good):
            key = tuple(good)
            if key not in program_histograms:
                ids = np.unique(np.concatenate([
                    programs_by_gene.indices[programs_by_gene.indptr[g]:programs_by_gene.indptr[g+1]]
                    for g in good]))
                program_histograms[key] = np.bincount(ids % 28, minlength=28) / max(1, len(ids))
            out[row, 20:48] = program_histograms[key]
    lipid_classes = ("PC", "PE", "PI", "PS", "PA", "PG", "TG", "DG", "SM", "CER")
    for row, feature in enumerate(names) if task in METABOLIC else ():
        info = (annotation or {}).get(feature, {})
        name = info.get("Standardized.name") or info.get("original_name") or info.get("display") or feature
        kind = identity.get(row)
        if kind in IDENTITY_BITS:
            out[row, IDENTITY_BITS[kind]] = 1.
        if task == "lipid" and kind not in ("explicitly_unknown_MS_features", None):
            match = re.match(r"^(PC|PE|PI|PS|PA|PG|TG|DG|SM|Cer)[\s(]+.*?(\d{1,3}):(\d{1,2})",
                             name, re.IGNORECASE)
            if match:
                out[row, 5] = 1.
                out[row, 6] = int(match[2]) / 100.
                out[row, 7] = int(match[3]) / 20.
                out[row, 10 + lipid_classes.index(match[1].upper())] = 1.
        mass, has_mass = finite_number(info, ("m.z", "Average.Mz", "ionMz"))
        rt, has_rt = finite_number(info, ("RT..min.", "Average.Rt.min."))
        out[row, 8:10] = mass / 1000., has_mass
        out[row, 48:50] = rt / 30., has_rt
        adduct = info.get("Reference.Ion") or info.get("Adduct.type") or info.get("Top annotation ion") or ""
        if adduct.strip():
            out[row, 50] = 1.
            out[row, 51] = 1. if adduct.rstrip()[-1] == "+" else -1. if adduct.rstrip()[-1] == "-" else 0.
        if kind == "reliable_compound_or_lipid_identity":
            formula = info.get("Formula") or ""
            if formula:
                counts = {k: int(n or "1") for k, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula.replace(" ", ""))}
                out[row, 52:59] = [counts.get(k, 0) ** .5 / 10. for k in ("C", "H", "N", "O", "S", "P", "Cl")]
                out[row, 59] = 1.
            for key in ("Super.class", "Main.class", "Sub.class"):
                if info.get(key):
                    out[row, 60 + stable_seed(key, info[key]) % 20] = 1.
    if task == "phosphosite":
        for row, feature in enumerate(names):
            site = re.search(r"_([STY])(\d+)$", feature)
            if site:
                out[row, 52 + "STY".index(site[1])] = 1.
                out[row, 55] = np.log1p(int(site[2])) / 10.
                out[row, 56] = 1.
    return out


@dataclass
class Assay:
    label: str
    task: str
    domain: int
    rows: np.ndarray
    y: np.ndarray
    raw: np.ndarray
    fit: np.ndarray
    monitor: np.ndarray
    historical: np.ndarray
    calibration: np.ndarray
    encoder_dev: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    eligible: np.ndarray
    probes: np.ndarray
    descriptors: np.ndarray
    local: np.ndarray
    cis: np.ndarray
    anonymous_ids: np.ndarray
    identity: np.ndarray
    inherited: bool


def target_scale(y, inherited):
    center, spread = scale_fit(y)
    if not inherited:
        observed = np.isfinite(y)
        count = observed.sum(0).clip(1)
        safe = np.where(observed, y, 0.)
        means = safe.sum(0, dtype=np.float64) / count
        var = (np.where(observed, (safe - means) ** 2, 0.).sum(0) / count)
        center, spread = means.astype(np.float32), np.maximum(var ** .5, .0001).astype(np.float32)
    return center, spread


class ProgramData:
    def __init__(self, release, scope, gem, arm, nmf_components=32, *, nested=None, encoder_validation=False,
                 program_graph=None):
        self.root, self.scope = release, scope
        self.contract = json.loads((scope / "contract.json").read_text())
        strata = json.loads((scope / "target_strata.json").read_text())
        self.arm = arm
        probe_path = Path(__file__).resolve().parent.parent / "configs" / "metabolic-program-probes.json"
        frozen_probes = json.loads(probe_path.read_text())
        if set(frozen_probes) != set(self.contract["metabolism_development_panels"]):
            raise ValueError("Frozen metabolic probe list disagrees with the evaluation contract")
        prepared = release / "prepared"
        if (file_digest(prepared / "manifest.json") != self.contract["prepared_manifest_sha256"]
                or file_digest(prepared / "split.npz") != self.contract["donor_split_sha256"]):
            raise ValueError("Wrong frozen RNA or donor split")
        train_panels = json.loads((scope / "E-train.json").read_text())
        study = Study(prepared, gem, self.contract["evaluation_seed"], self.contract["evaluation_targets"],
                      added=release / "assays", panel_scope=train_panels, split="inner", separate_assays=True)
        self.donor = study.prepared.donors
        self.x = study.x
        self.historical = study.validation_mask.copy()
        if nested is None:
            self.support, self.monitor, self.calibration = donor_partition(self.donor, study.fit_mask, arm)
        else:
            self.support, self.monitor, self.calibration = nested_partition(self.donor, study.fit_mask, *nested)
            self.historical[:] = False
        self.encoder_dev = np.zeros(len(self.support), dtype=bool)
        if encoder_validation:
            hold = {d for d in set(self.donor[self.support]) if stable_seed("round2-encoder-dev", d) % 5 == 0}
            self.encoder_dev = self.support & np.isin(self.donor, list(hold))
            self.support = self.support & ~self.encoder_dev
        self.rows = np.flatnonzero(self.support)
        protected_file = release / "registry/protected_donors.csv"
        with protected_file.open(newline="") as stream:
            protected = {row["donor_sha256"] for row in csv.DictReader(stream)}
        allow = self.support | self.monitor | self.calibration | self.historical | self.encoder_dev
        if protected & set(self.donor[allow]):
            raise ValueError("Protected donors in ProgramHub data")
        self.mean, self.std = moments(self.x, self.rows)
        self.edges = programs(self.x, self.rows, study.prior, nmf_components) if program_graph is None else program_graph
        if self.edges.shape[1] != self.x.shape[1] or not np.isfinite(self.edges.data).all():
            raise ValueError("Program graph differs from the frozen RNA axis")
        self.assays = {}
        self.by_task = {name: [] for name in FAMILY}
        self.count_anonymous = 0
        genes = list(study.axis)
        atlas = study.prepared.receipt
        self.input_sha = {"prepared": study.prepared.digest,
                          "split": self.contract["donor_split_sha256"],
                          "scope": file_digest(scope / "contract.json"),
                          "strata": file_digest(scope / "target_strata.json"),
                          "protected_registry": file_digest(protected_file),
                          "train_panels": file_digest(scope / "E-train.json"),
                          "added_assays": study.added_sha256, "descriptor_axes": {}, "feature_metadata": {},
                          "probe_ids": file_digest(probe_path),
                          "gene_axis": hashlib.sha256("\n".join(genes).encode()).hexdigest()}
        self.gene_axis = genes
        for panel in study.slices:
            if panel.task not in FAMILY:
                continue
            inherited = panel.label in atlas["sources"]
            axis_path = release / "sparse" / f"{panel.label}.axes.npz"
            path = (prepared if inherited else release / "assays") / f"{panel.label}.npz"
            with np.load(path, allow_pickle=False) as measured:
                if not np.array_equal(measured["rows"], panel.global_rows):
                    raise ValueError(f"Assay row order changed for {panel.label}")
                raw = measured["targets"].astype(np.float32, copy=False)
            if axis_path.is_file():
                self.input_sha["descriptor_axes"][panel.label] = file_digest(axis_path)
                with np.load(axis_path, allow_pickle=False) as axes:
                    if not np.array_equal(axes["rna_rows"], panel.global_rows):
                        raise ValueError(f"Descriptor row order changed for {panel.label}")
                    names = axes["targets"].astype(str)
            elif inherited:
                names = atlas["assay_keys"] if panel.task == "abundance" else atlas["genes"]
            else:
                raise ValueError(f"Frozen descriptor axis missing for {panel.label}")
            if len(names) != raw.shape[1]:
                raise ValueError(f"Target descriptor count differs for {panel.label}")
            fit = np.flatnonzero(self.support[panel.global_rows])
            monitor = np.flatnonzero(self.monitor[panel.global_rows])
            historical = np.flatnonzero(self.historical[panel.global_rows])
            calibration = np.flatnonzero(self.calibration[panel.global_rows])
            encoder_dev = np.flatnonzero(self.encoder_dev[panel.global_rows])
            # Do not materialize usable values for protected/unselected rows.
            raw[~allow[panel.global_rows]] = np.nan
            if np.isinf(raw).any():
                raise ValueError(f"Infinite measured values in {panel.label}")
            center, spread = target_scale(raw[fit], inherited)
            val = (raw - center) / spread
            if inherited:
                val = np.clip(val, -8., 8.)
            eligible = np.flatnonzero(np.isfinite(val[fit]).sum(0) >= 8)
            if panel.task == "dependency" and raw.shape[1] == len(study.prepared.dependency_transfer):
                eligible = eligible[~study.prepared.dependency_transfer[eligible]]
            if panel.label in frozen_probes:
                probes = np.asarray(frozen_probes[panel.label], dtype=np.int64)
                if (probes.ndim != 1 or not len(probes) or np.any(probes < 0)
                        or np.any(probes >= raw.shape[1]) or len(set(probes)) != len(probes)):
                    raise ValueError(f"Invalid frozen probes for {panel.label}")
            else:
                rng = np.random.default_rng(stable_seed("fit-only-probes", panel.label, 3019))
                probes = rng.permutation(eligible)[:self.contract["evaluation_targets"]]
            identity = {i: tag for tag, indexes in strata.get(panel.label, {}).items() for i in indexes}
            tagged = (identity_labels(strata, panel.label, probes) if panel.label in strata
                      else np.repeat("other_or_unresolved", len(probes)))
            local = panel.anchors[:, :32].astype(np.int64)
            cis = local[:, 0] if panel.task in ("protein", "phosphosite", "dependency", "rppa") else (
                np.full(len(local), -1, np.int64))
            meta, meta_sha = assay_annotations(release, panel.label)
            if meta_sha:
                self.input_sha["feature_metadata"][panel.label] = meta_sha
            descr = target_covariates(panel.task, names, local, identity, self.edges, meta)
            anonymous = np.full(len(names), -1, dtype=np.int64)
            if panel.task in METABOLIC:
                # Missing molecular annotations allow a panel-private learned offset
                # only for the frozen panel's supported seen targets.
                ind = [i for i in eligible if identity.get(int(i)) != "reliable_compound_or_lipid_identity"]
                anonymous[ind] = np.arange(self.count_anonymous, self.count_anonymous + len(ind))
                self.count_anonymous += len(ind)
            assay = Assay(panel.label, panel.task, panel.domain, panel.global_rows, val, raw,
                          fit, monitor, historical, calibration, encoder_dev, center, spread, eligible, probes,
                          descr, local, cis, anonymous, tagged, inherited)
            self.assays[panel.label] = assay
            if len(fit) >= 8 and len(eligible) >= 2 and panel.label != "TCGA_RPPA_WeakPair":
                self.by_task[panel.task].append(assay)
        self.n_panels = len(study.slices)
        if any(not assays for assays in self.by_task.values()):
            raise ValueError("At least one planned family lacks an eligible fitting assay")

    def torch_members(self, device):
        coord = self.edges.tocoo()
        ij = torch.as_tensor(np.stack([coord.row, coord.col]), device=device)
        return torch.sparse_coo_tensor(ij, torch.as_tensor(coord.data, device=device), self.edges.shape).coalesce()

    def rna(self, rows, device):
        raw = self.x[rows]
        return (torch.as_tensor(np.nan_to_num(raw, nan=0.), device=device),
                torch.as_tensor(np.isfinite(raw), device=device))

    def targets(self, panel, columns, device):
        return dict(descriptor=torch.as_tensor(panel.descriptors[columns], device=device),
                    local_idx=torch.as_tensor(panel.local[columns], device=device),
                    family=FAMILY[panel.task], panel_id=panel.domain,
                    cis_idx=torch.as_tensor(panel.cis[columns], device=device),
                    target_id=torch.as_tensor(panel.anonymous_ids[columns], device=device))


class Tape:
    def __init__(self, data, batch, targets, mix, seed):
        self.data, self.batch, self.targets, self.seed = data, batch, targets, seed
        self.schedule = MULTI_TAPE if mix == "multi" else MET_TAPE
        self.cache = {}
        self.pools = {}

    def _visit(self, step):
        cycle, slot = divmod(step, len(self.schedule))
        task = self.schedule[slot]
        n = cycle * self.schedule.count(task) + self.schedule[:slot].count(task)
        return task, n

    def _rows(self, panel, visit):
        # A panel cycles through randomized donors. Each independent donor gets
        # one position before any can be sampled again; repeated profiles rotate.
        if panel.label not in self.pools:
            measured = np.isfinite(panel.y[np.ix_(panel.fit, panel.eligible)]).any(1)
            positions = panel.fit[measured]
            donors = self.data.donor[panel.rows[positions]]
            self.pools[panel.label] = [positions[donors == d] for d in np.unique(donors)]
        pools = self.pools[panel.label]
        steps = max(1, (len(pools) + self.batch - 1) // self.batch)
        epoch, batch_idx = divmod(visit, steps)
        if self.cache.get(panel.label, (-1,))[0] != epoch:
            rng = np.random.default_rng(stable_seed("donors", self.seed, panel.label, epoch))
            order = rng.permutation(len(pools))
            groups = [pools[i] for i in order]
            self.cache[panel.label] = (epoch, np.array([g[epoch % len(g)] for g in groups]))
        order = self.cache[panel.label][1]
        start = batch_idx * self.batch
        return order[start:start + self.batch]

    def get(self, step):
        task, n = self._visit(step)
        pool = self.data.by_task[task]
        visit, pi = divmod(n, len(pool))
        panel = pool[pi]
        rows = self._rows(panel, visit)
        observed = np.isfinite(panel.y[np.ix_(rows, panel.eligible)]).any(0)
        active = panel.eligible[observed]
        rng = np.random.default_rng(stable_seed("targets", self.seed, panel.label, visit))
        columns = np.sort(rng.choice(active, min(self.targets, len(active)), replace=False))
        return panel, rows, columns


def p0_rows(fit_rows, seed, step, batch):
    length = (len(fit_rows) + batch - 1) // batch
    epoch, k = divmod(step, length)
    return np.random.default_rng(stable_seed("rna-shuffle", seed, epoch)).permutation(fit_rows)[k*batch:(k+1)*batch]
