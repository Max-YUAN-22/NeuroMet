"""Role-separated fit entry points for UnitedMet and the v1.2 development folds."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from data_pipeline.download import file_digest
from metacompass.metabolic_program_compare import study_groups
from metacompass.metabolic_program_data import nested_partition
from metacompass.metabolic_unitedmet_native import RENAL, SCOPES, cohort_packets, native_rows, reference_ranks
from metacompass.nextgen_adaptive_metaridge import AdaptiveMetaRidge
from metacompass.nextgen_deepkernel import fit_deepkernel, fit_deepkernel_v2, fit_flux_kernel
from metacompass.nextgen_data import Profiles, disjoint, require_separate, seal, source_sha
from metacompass.nextgen_fluxrank import ARMS, SEEDS, SEEDS_V2, fit_predict, match_genes
from metacompass.v8_optimization import internal_donor_mask


def _renal_profile(study, packet, rows):
    sample, donor = (packet[k][rows].astype(str) for k in ("sample", "donor"))
    donor = np.where(donor != "", donor, sample)
    return Profiles(np.log1p(packet["x"][rows]), sample, donor, np.repeat(study, len(sample)),
                    packet["genes"].astype(str), packet["target_axis"].astype(str))


def renal_roles(packets, query, scope):
    if scope not in SCOPES or query not in RENAL:
        raise ValueError("An approved UnitedMet scope and rotation are required")
    rows = native_rows(packets, query, scope)
    held = _renal_profile(query, packets[query], rows[query])
    for study in RENAL:
        if study == query:
            continue
        packet = packets[study]
        donor = np.where(packet["donor"] != "", packet["donor"], packet["sample"])
        # The paper specimen roster retains the historical query specimens.
        # Known donor aliases of those specimens are still excluded from fitting.
        rows[study] = rows[study] & ~np.isin(donor, held.donor)
        require_separate(donor[rows[study]], held.donor)
        assert not np.any(np.isin(donor[rows[study]], held.donor))
    return rows, held


def renal_aliases(author_map):
    source = pd.read_csv(author_map, usecols=["sub_dir", "RNAID", "MetabID"], dtype=str)
    aliases = {study: dict(zip(group.RNAID, group.MetabID, strict=True))
               for study, group in source.groupby("sub_dir")}
    return source, aliases


def renal_assay(path, packet, author_link, rows):
    """Parse identifiers first, then decode only the designated specimen labels."""
    id_frame = pd.read_csv(path, usecols=[0], dtype=str, keep_default_na=False)
    id_name = id_frame.columns[0]
    ids = id_frame[id_name]
    by_met = {v: hashlib.sha256(k.encode()).hexdigest() for k, v in author_link.items()}
    sample = [by_met[m] for m in ids]
    if len(sample) != len(set(sample)) or set(sample) != set(packet["sample"]):
        raise ValueError("Reference RNA/assay specimen membership differs")
    columns = list(packet["target_axis"][packet["assay_header_member"]])
    keep = np.isin(sample, packet["sample"][rows])
    to_skip = set(np.flatnonzero(~keep) + 1)
    frame = pd.read_csv(path, index_col=0, usecols=[id_name, *columns], skiprows=to_skip,
                        dtype={id_name: str})
    frame.index = [by_met[m] for m in frame.index.astype(str)]
    if set(frame.index) != set(packet["sample"][rows]) or set(frame.columns) != set(columns):
        raise ValueError("Selected reference RNA or target assay axis differs")
    return frame.reindex(index=packet["sample"][rows], columns=packet["target_axis"]).to_numpy(dtype=float)


def renal_training_inputs(args):
    packets = cohort_packets(args.inputs)
    rows, query = renal_roles(packets, args.query, args.scope)
    prior = json.loads(args.target_map.read_text())
    if prior["target_axis"] != query.targets.tolist() or prior["gene_axis"] != query.genes.tolist():
        raise ValueError("Renal prior axis differs from the frozen RNA-only packets")
    references = [s for s in RENAL if s != args.query]
    profiles = [_renal_profile(s, packets[s], rows[s]) for s in references]
    if len(profiles) != 3 or args.query in references:
        raise ValueError("The rotation must specify three separate reference studies")
    assert args.query not in references
    fit = Profiles(*(np.concatenate([getattr(p, key) for p in profiles])
                     for key in ("x", "sample", "donor", "study")), query.genes, query.targets)
    disjoint(fit, query)
    _, aliases = renal_aliases(args.author_map)
    y = np.concatenate([reference_ranks(renal_assay(args.assays / f"matched_Harmonized_{RENAL[s]}.csv",
                                                    packets[s], aliases[s], rows[s])) for s in references])
    return fit, y, query, [r["parent"] for r in prior["targets"]], packets[args.query]["assay_header_member"]


def renal_run(args, registry):
    fit, y, query, parents, support = renal_training_inputs(args)
    fit_and_seal(args, fit, y, query, parents, registry,
                 "study", args.out / args.scope / args.query, query_target_support=support)


def selected_assay(path, mask, targets):
    """Decode selected cells from the frozen row-major assay member."""
    with ZipFile(path) as archive, archive.open("targets.npy") as stream:
        headers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, column_major, dtype = headers[np.lib.format.read_magic(stream)](stream)
        if len(shape) != 2 or shape[0] != len(mask) or column_major or dtype.kind not in "fiu":
            raise ValueError("Expected the registered row-major assay layout")
        if min(targets) < 0 or max(targets) >= shape[1]:
            raise ValueError("Registered assay target index is out of bounds")
        stride, start = shape[1] * dtype.itemsize, stream.tell()
        output = np.empty((int(mask.sum()), len(targets)), dtype=float)
        for i, row in enumerate(np.flatnonzero(mask)):
            stream.seek(start + int(row) * stride)
            output[i] = np.frombuffer(stream.read(stride), dtype=dtype)[targets]
        return output


@dataclass(frozen=True)
class V12Inputs:
    release: Path
    contract: dict
    manifest: dict
    rna: np.ndarray
    donor: np.ndarray
    allowed: np.ndarray
    folds: tuple
    mapping: dict

    @classmethod
    def open(cls, release, scope, target_map):
        prepared = release / "prepared"
        contract_path = scope / "contract.json"
        contract = json.loads(contract_path.read_text())
        manifest_path, split_path = prepared / "manifest.json", prepared / "split.npz"
        if file_digest(manifest_path) != contract["prepared_manifest_sha256"]:
            raise ValueError("v1.2 RNA manifest does not match the frozen scope")
        manifest = json.loads(manifest_path.read_text())
        split_sha = file_digest(split_path)
        if split_sha != manifest["sha256"]["split.npz"] or split_sha != contract["donor_split_sha256"]:
            raise ValueError("v1.2 split fingerprint does not match the registered scope")
        with np.load(split_path, allow_pickle=False) as split:
            donor, held = split["donor"].astype(str), split["held"]
        if donor.ndim != 1 or held.shape != donor.shape or held.dtype != bool or np.any(donor == ""):
            raise ValueError("Invalid frozen v1.2 donor roles")
        internal = internal_donor_mask(donor, held)
        allowed = ~(held | internal)
        require_separate(donor[allowed], donor[~allowed])
        folds = tuple(nested_partition(donor, allowed, i, 2, 0, 3019)[1] for i in range(3))
        if not np.array_equal(np.stack(folds).sum(0), allowed):
            raise ValueError("v1.2 outer folds do not partition eligible source donors")
        # The published mapping freezes endpoint coordinates for paired evaluation.
        mapping = json.loads(target_map.read_text())
        if mapping["scope_sha256"] != file_digest(contract_path):
            raise ValueError("v1.2 target map belongs to a different scope")
        rna = np.load(prepared / "bulk.npy", mmap_mode="r", allow_pickle=False)
        if rna.shape != (len(donor), len(manifest["bulk_axis"])):
            raise ValueError("v1.2 RNA coordinates differ from the manifest")
        assert not np.any(allowed & held)
        return cls(release, contract, manifest, rna, donor, allowed, folds, mapping["panels"])

    def panel(self, name):
        if name not in self.contract["metabolism_development_panels"]:
            raise ValueError("v1.2 assay is outside the registered development scope")
        source = "prepared" if name in self.manifest["sources"] else "assays"
        path = self.release / source / f"{name}.npz"
        with np.load(path, allow_pickle=False) as assay:
            rows = assay["rows"]
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0)
                or np.any(rows >= len(self.rna)) or len(np.unique(rows)) != len(rows)):
            raise ValueError("Invalid RNA coordinates in a v1.2 assay packet")
        targets = np.asarray([r["target"] for r in self.mapping[name]])
        if targets.dtype.kind not in "iu" or len(np.unique(targets)) != len(targets):
            raise ValueError("Invalid frozen v1.2 target coordinates")
        return path, rows, targets

    def profile(self, name, rows, targets):
        if not self.allowed[rows].all():
            raise ValueError("Requested v1.2 profiles include a sealed donor role")
        assert self.allowed[rows].all()
        study = study_groups(self.contract, [name])[name]
        return Profiles(self.rna[rows], rows.astype(str), self.donor[rows], np.repeat(study, len(rows)),
                        np.asarray(self.manifest["bulk_axis"], dtype=str), targets.astype(str))

    def fit_role(self, rows, outer):
        if outer not in range(len(self.folds)):
            raise ValueError("Unknown v1.2 outer fold")
        query = self.folds[outer][rows]
        train = self.allowed[rows] & ~query
        require_separate(self.donor[rows[train]], self.donor[rows[~train]])
        assert not np.any(train & query) and self.allowed[rows[train]].all()
        return train, query


def v12_run(args, registry):
    data = V12Inputs.open(args.release, args.scope, args.target_map)
    names = data.contract["metabolism_development_panels"]
    for name in (args.panel,) if args.panel else names:
        path, rows, targets = data.panel(name)
        train, held = data.fit_role(rows, args.outer)
        fit = data.profile(name, rows[train], targets)
        query = data.profile(name, rows[held], targets)
        disjoint(fit, query)
        labels = selected_assay(path, train, targets)
        fit_and_seal(args, fit, labels, query, [r["parent"] for r in data.mapping[name]], registry,
                     "donor", args.out / f"outer-{args.outer}" / name)


def fit_and_seal(args, fit, y, query, parents, registry, strategy, out, query_target_support=None):
    if out.exists():
        raise FileExistsError(out)
    start = perf_counter()
    if args.model == "adaptive":
        cols = sorted(set(match_genes(fit.genes, registry).values()))
        method = AdaptiveMetaRidge(metabolic_genes=fit.genes[cols], alignment=args.alignment)
        values, info = method.fit_predict(fit, y, query, strategy=strategy)
        seeds, hardware = 3019, "CPU"
    elif args.model == "deepkernel":
        values, info = fit_deepkernel(fit, y, query, strategy=strategy, registry=registry, device=args.device,
                                      seeds=tuple(args.seeds), progress=lambda msg: print(msg, flush=True))
        seeds = list(args.seeds)
        hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    elif args.model == "deepkernel-v2":
        values, info = fit_deepkernel_v2(fit, y, query, strategy=strategy, registry=registry, device=args.device,
                                         seeds=tuple(args.seeds), standardize=args.benchmark == "v12",
                                         progress=lambda msg: print(msg, flush=True))
        seeds = list(args.seeds)
        hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    elif args.model == "adaptive-flux":
        values, info = fit_flux_kernel(fit, y, query, strategy=strategy, registry=registry, parents=parents)
        seeds, hardware = 3019, "CPU"
    else:
        values, info = fit_predict(fit, y, query, registry=registry, parents=parents, arms=args.arms,
                                   strategy=strategy, device=args.device, seeds=tuple(args.seeds),
                                   scale=args.ensemble_scale, progress=lambda msg: print(msg, flush=True))
        seeds = list(args.seeds)
        if tuple(args.arms) == ("ranknet",) and len(seeds) == 5:
            values = {"ranknet_5seed": values["ranknet"]}
        hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    if query_target_support is not None:
        assert len(query_target_support) == len(query.targets)
        for pred in values.values():
            pred[:, ~query_target_support] = np.nan
    seal(out, query, values, info | {
        "seed": seeds, "git_sha": source_sha(), "gpu_model": hardware, "query_outcomes_read": 0,
        "wall_seconds": perf_counter() - start, "fit_donors": len(np.unique(fit.donor)),
        "query_donors": len(np.unique(query.donor)), "strategy": strategy,
        "reference_studies": np.unique(fit.study).tolist(),
    })
    print(f"Sealed {args.model} forecasts at {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="benchmark", required=True)
    renal = sub.add_parser("renal")
    renal.add_argument("--query", choices=RENAL, required=True)
    renal.add_argument("--scope", choices=SCOPES, required=True)
    for key in ("inputs", "assays", "author-map"):
        renal.add_argument(f"--{key}", type=Path, required=True)
    v12 = sub.add_parser("v12")
    v12.add_argument("--outer", choices=range(3), type=int, required=True)
    for key in ("release", "scope"):
        v12.add_argument(f"--{key}", type=Path, required=True)
    v12.add_argument("--panel")
    for cmd in (renal, v12):
        for key in ("registry", "target-map", "out"):
            cmd.add_argument(f"--{key}", type=Path, required=True)
        cmd.add_argument("--model", choices=("adaptive", "fluxrank", "deepkernel", "deepkernel-v2", "adaptive-flux"), required=True)
        cmd.add_argument("--alignment", choices=("inductive", "quantile"), default="inductive")
        cmd.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
        cmd.add_argument("--seeds", type=int, nargs="+")
        cmd.add_argument("--ensemble-scale", choices=("rank", "z", "none"), default="rank")
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        cmd.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.seeds is None:
        standalone_ranknet = args.model == "fluxrank" and tuple(args.arms) == ("ranknet",)
        args.seeds = SEEDS_V2 if args.model == "deepkernel-v2" or standalone_ranknet else SEEDS
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    registry = json.loads(args.registry.read_text())
    with threadpool_limits(args.threads):
        (renal_run if args.benchmark == "renal" else v12_run)(args, registry)


if __name__ == "__main__":
    main()
