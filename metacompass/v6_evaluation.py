"""Lock byte-identical clinical forecasts, then score independent and historical cohorts."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metacompass.v5_data import CAMP_EXTERNAL, V5Data
from metacompass.v5_experiment import _support
from metacompass.v6_baselines import training_hash, wide_inputs
from metacompass.v6_experiment import aligned, cohorts, digest, hash_axis, historical_queries, save_json, scored_targets

REPORT = Path("docs/metabolic-v6-results")
RUN = Path("artifacts/metabolic-v6")


def query_metadata(cohort):
    if len(set(cohort.sample_ids)) != len(cohort.x) or len(set(cohort.target_keys)) != len(cohort.target_keys):
        raise ValueError(f"Repeated patient or assay identity in {cohort.name}")
    if len(cohort.target_features) != len(cohort.target_keys):
        raise ValueError(f"Assay identity and feature axes differ in {cohort.name}")
    return dict(ids=hash_axis(cohort.sample_ids), target_keys=hash_axis(cohort.target_keys),
                target_features=hash_axis(cohort.target_features), **cohort.input_sha256)


def record_digest(hashes, path, expected=None):
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Previously sealed input changed: {path}")
    hashes[str(path)] = actual


def check_comparators(args, selection, training, held, keys, support, hashes):
    base = args.baseline.parent
    base_seal = base / "baseline_lock.json"
    probe_seal = args.probe.parent / "probe_forecast_manifest.json"
    for path in (base_seal, probe_seal):
        record_digest(hashes, path)
    baseline = json.loads(base_seal.read_text())
    probe = json.loads(probe_seal.read_text())
    record_digest(hashes, args.baseline, baseline["forecasts_sha256"])
    record_digest(hashes, args.probe, probe["forecasts_sha256"])
    record_digest(hashes, base / "selection.json", baseline["selection_sha256"])
    if selection["baseline_selection_sha256"] != baseline["selection_sha256"]:
        raise ValueError("Selected baseline differs from its forecast seal")
    fitted = json.loads((base / "selection.json").read_text())
    families = fitted["selection"]
    if max(families, key=lambda m: families[m]["development_full"]) != selection["primary_baseline"]:
        raise ValueError("Primary baseline differs from the development winner")
    record_digest(hashes, "metacompass/v6_baselines.py", fitted["code_sha256"])
    record_digest(hashes, "metacompass/v6_pretrain_probe.py", probe["script_sha256"])
    record_digest(hashes, base / "dev_forecasts.npz", selection["blend"]["oof_sha256"])
    for path, expected in selection["seed_files"].items():
        record_digest(hashes, path, expected)
    probe_dev = REPORT / "pretraining" / "probe"
    record_digest(hashes, probe_dev / "probe_macro.csv", probe["development_sha256"])
    record_digest(hashes, probe_dev / "probe_manifest.json", probe["manifest_sha256"])
    probe_fitted = json.loads((probe_dev / "probe_manifest.json").read_text())
    if probe["checkpoint_sha256"] not in probe_fitted["checkpoints"].values():
        raise ValueError("Probe encoder absent from development manifest")
    for path, expected in probe_fitted["checkpoints"].items():
        record_digest(hashes, path, expected)
    if not all(training == source for source in (fitted["fixed_training_hashes"],
                                                  baseline["training_hashes"], probe_fitted["training"])):
        raise ValueError("Comparator training data differ from the neural refit")
    if {c.name: c.input_sha256 for c in held} != probe["query_metadata"]:
        raise ValueError("Probe and final query inputs differ")
    if {c.name: list(c.sample_ids) for c in held} != baseline["query_sample_ids"]:
        raise ValueError("Baseline and final patients differ")
    with np.load(base / "dev_forecasts.npz") as oof:
        if list(oof["keys"]) != keys or str(oof["model"]) != selection["primary_baseline"]:
            raise ValueError("Blend comparator or target order differs from development")
    if not np.array_equal(baseline["support"], support):
        raise ValueError("Baseline support mask changed")


def array_digest(arrays):
    value = hashlib.sha256()
    for array in arrays:
        value.update(np.ascontiguousarray(array).view(np.uint8))
    return value.hexdigest()


def input_spec(data, train, held, wide):
    genes = list(data.axis["genes"])
    inputs = [c.x for c in train + held]
    if wide:
        aligned_wide = wide_inputs(data, train + held)
        vocabulary = sorted(set(data._ccle.genes) | set(genes))
        curated = set(genes)
        extra = [j for j, g in enumerate(vocabulary) if g not in curated]
        genes.extend(vocabulary[j] for j in extra)
        inputs = [np.column_stack((x, c.x[:, extra])) for x, c in zip(inputs, aligned_wide, strict=True)]
    return dict(genes=hash_axis(genes), inputs=array_digest(inputs[:len(train)]),
                query_input=array_digest(inputs[len(train):]))


def verify_refit(audit, curve, expected, epoch, donors):
    if audit["configuration"] != expected:
        mismatched = sorted(k for k in set(audit["configuration"]) | set(expected)
                            if audit["configuration"].get(k) != expected.get(k))
        raise ValueError(f"Refit specification differs in {mismatched}")
    if audit["unique_per_epoch"] != donors or list(curve.epoch) != list(range(1, epoch + 1)):
        raise ValueError("Refit donor coverage or epoch differs from selection")
    if set(curve.seed) != {expected["seed"]} or set(curve["mode"]) != {expected["mode"]} or set(curve.fold) != {"all"}:
        raise ValueError("Training curve belongs to a different fit")
    if int(curve.updates.iloc[-1]) != audit["updates"]:
        raise ValueError("Refit update count differs from its audit")


def make_lock(args):
    if args.lock.exists():
        raise FileExistsError(f"Lock already exists: {args.lock}")
    selection = json.loads(args.selection.read_text())
    data = V5Data("data/v3")
    train = cohorts(data, True)
    held = historical_queries(data)
    if [c.name for c in held] != [s for s in CAMP_EXTERNAL if s != "BRCA2"] + ["GBM"]:
        raise ValueError("Query cohorts differ from the registered historical and prospective studies")
    if len(held[-1].x) != 74 or any(c.y is not None for c in held):
        raise ValueError("Unexpected prospective patient count or query outcomes loaded during lock")
    keys = sorted({k for c in train for k in c.target_keys})
    y = np.concatenate([aligned(c, keys) for c in train])
    sources = np.concatenate([np.repeat(c.name,len(c.x)) for c in train])
    support = _support(y, sources)[0]
    mapping = data.graph_mapping()
    mapped = np.array([k in mapping for k in keys])
    inputs = {c.name: query_metadata(c) for c in held}
    payload = {"keys":np.array(keys), "support":support, "mapped":mapped}
    for c in held:
        payload["ids__"+c.name] = np.asarray(c.sample_ids,dtype=str)
    hashes = {str(args.selection): digest(args.selection)}
    training = {c.name: training_hash(c) for c in train}
    check_comparators(args, selection, training, held, keys, support, hashes)
    for c in held:
        # Opaque file digest. Values are only decoded in score(), after the lock.
        record_digest(hashes, data.camp_root / c.name / "metabolite.local.npz")
    for path in [data.camp_root / "GBM" / name for name in
                 ("sample_registry.local.csv", "gene_registry.csv", "metabolite_registry.json")]:
        record_digest(hashes, path)
    record_digest(hashes, data.camp_root / "source_members" / "PreprocessedData_GBM.xlsx")
    gbm_identity = json.loads((REPORT / "gbm_identity.json").read_text())
    for name, key in (("cptac_cases.json", "gdc_sha256"), ("gbm_cptac_clinical.tsv", "clinical_sha256")):
        record_digest(hashes, Path("data/v6/gdc") / name, gbm_identity[key])
    if gbm_identity["order_sha256"] != held[-1].input_sha256["case_linkage"]:
        raise ValueError("GBM RNA and metabolomics patient linkage changed")
    config = json.loads(Path("configs/metabolic_v6.json").read_text())
    if selection["seeds"] != config["seeds"]:
        raise ValueError("Unexpected confirmation or refit seeds")
    if "pretrained" in selection:
        record_digest(hashes, selection["pretrained"], selection["encoder_sha256"])
    base_spec = dict(keys=hash_axis(keys), fit={c.name: hash_axis(c.sample_ids) for c in train},
                     query={c.name: hash_axis(c.sample_ids) for c in held}, labels=array_digest([y]),
                     graph=data.corpus_hashes["network"], config=config)
    input_specs = {}
    donors = {c.name: len(c.x) for c in train}
    all_models = []
    for file in [args.baseline, args.probe]:
        with np.load(file, allow_pickle=False) as archive:
            if list(archive["keys"]) != keys or not np.array_equal(archive["support"],support):
                raise ValueError(f"Comparison panel differs in {file}")
            models = sorted({s.split("__")[0] for s in archive.files if "__" in s and not s.startswith("ids__")})
            if set(models) & set(all_models):
                raise ValueError("Duplicate model name")
            all_models.extend(models)
            for c in held:
                if not np.array_equal(archive["ids__"+c.name],c.sample_ids):
                    raise ValueError(f"Comparison donor order differs in {c.name}")
                for model in models:
                    payload[model+"__"+c.name] = archive[model+"__"+c.name]
    for mode, spec in selection["models"].items():
        if mode in all_models:
            raise ValueError(f"Duplicate neural model name: {mode}")
        collected = {c.name:[] for c in held}
        wide = "wide" in mode
        if wide not in input_specs:
            input_specs[wide] = input_spec(data, train, held, wide)
        for seed in selection["seeds"]:
            prefix = args.neural / f"{mode}-{spec['view']}-all-{seed}"
            prediction_path = prefix.with_suffix(".npz")
            state_path = prefix.with_suffix(".pt")
            audit_path = prefix.with_suffix(".json")
            audit = json.loads(audit_path.read_text())
            curve_path = prefix.with_suffix(".csv")
            record_digest(hashes, state_path, audit["state_sha256"])
            record_digest(hashes, prediction_path, audit["forecasts_sha256"])
            record_digest(hashes, audit_path)
            record_digest(hashes, curve_path)
            expected = dict(**base_spec, **input_specs[wide], seed=seed, mode=mode, view=spec["view"],
                            width=spec.get("width", config["width"]), balance=spec["balance"],
                            pretrained=selection["encoder_sha256"] if mode.startswith("pre") else None)
            verify_refit(audit, pd.read_csv(curve_path), expected, spec["epoch"], donors)
            with np.load(prediction_path) as archive:
                if list(archive["keys"])!=keys or not np.array_equal(archive["support"],support):
                    raise ValueError("Neural panel differs")
                for c in held:
                    if not np.array_equal(archive["ids__"+c.name],c.sample_ids):
                        raise ValueError(f"Donor order differs in {c.name}")
                    pred = archive[f"{mode}__{c.name}"]
                    payload[f"{mode}@{seed}__{c.name}"] = pred
                    collected[c.name].append(pred)
        for c in held:
            payload[f"{mode}__{c.name}"] = np.mean(collected[c.name],axis=0)
        all_models.append(mode)
    blend = selection["blend"]
    for c in held:
        baseline = payload[selection["primary_baseline"]+"__"+c.name]
        candidate = payload[selection["primary_model"]+"__"+c.name]
        payload["development_blend__"+c.name] = (1-blend["weight"])*baseline + blend["weight"]*blend["scale"]*candidate
    all_models.append("development_blend")
    for name,values in payload.items():
        if "__" in name and not name.startswith("ids__"):
            study = name.split("__")[1]
            if values.shape!=(len(payload["ids__"+study]),len(keys)) or not np.isfinite(values).all():
                raise ValueError(f"Invalid forecast {name}")
    for path in ["docs/metabolic-v6-results/protocol.md","docs/metabolic-v6-results/gbm_identity.json",
                 "metacompass/v6_gbm.py","metacompass/v6_evaluation.py","models/metabolic_v6.py",
                 "metacompass/v5_data.py", "metacompass/v5_experiment.py", "metacompass/v6_corpus.py",
                 "metacompass/v6_corpus_fuscc.py", "metacompass/v6_pretrain.py", "metacompass/v6_select.py",
                 "metacompass/v6_experiment.py","configs/metabolic_v6.json"]:
        hashes[path]=digest(path)
    args.bundle.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.bundle,**payload)
    hashes[str(args.bundle)] = digest(args.bundle)
    save_json(args.lock,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                             models=all_models, selection=selection, query_inputs=inputs, hashes=hashes,
                             training_ids=base_spec["fit"], training_sha256=training,
                             targets=len(keys),support=int(support.sum()),mapped=int((support&mapped).sum()),
                             bootstrap=400,seed=62026,bundle=str(args.bundle)))


def score(args):
    lock = json.loads(args.lock.read_text())
    for name,expected in lock["hashes"].items():
        if digest(name)!=expected:
            raise ValueError(f"Locked input changed: {name}")
    pack=np.load(lock["bundle"])
    base=lock["selection"]["primary_baseline"]
    primary=lock["selection"]["primary_model"]
    models=lock["models"]
    mode_indices={m:i for i,m in enumerate(models)}
    panels=["full","mapped"]
    rng=np.random.default_rng(lock["seed"])
    individual, per_target, bootstrap, observed = [], [], {}, {}
    data=V5Data("data/v3")
    meta=historical_queries(data)
    for c in meta:
        details=query_metadata(c)
        if details!=lock["query_inputs"][c.name] or not np.array_equal(c.sample_ids,pack["ids__"+c.name]):
            raise ValueError("Changed query")
    for c in historical_queries(data,scoring=True):
        truth=aligned(c,pack["keys"])
        # Drop ineligible columns once, before applying paired patient draws.
        supported=pack["support"] & np.isfinite(scored_targets(truth,np.zeros_like(truth)))
        truth=truth[:,supported]
        keys=pack["keys"][supported]
        masks=[np.ones(len(keys),dtype=bool),pack["mapped"][supported]]
        predictions={}
        for model in [k.split("__")[0] for k in pack.files if k.endswith("__"+c.name) and not k.startswith("ids__")]:
            p=pack[f"{model}__{c.name}"][:,supported]
            r=scored_targets(truth,p)
            for key,n,rho,is_mapped in zip(keys,np.isfinite(truth).sum(0),r,masks[1]):
                per_target.append((c.name,model,key,n,rho,is_mapped))
            for panel,mask in zip(panels,masks):
                individual.append((c.name,model,panel,len(truth),int(mask.sum()),float(np.nanmedian(r[mask]))))
            if model in models:
                predictions[model]=p
        actual=np.array([[np.nanmedian(scored_targets(truth,predictions[m])[mask]) for mask in masks] for m in models])
        samples=np.empty((lock["bootstrap"],len(models),2))
        for j in range(len(samples)):
            rows=rng.integers(len(truth),size=len(truth))
            for i,m in enumerate(models):
                r=scored_targets(truth[rows],predictions[m][rows])
                samples[j,i]=[np.nanmedian(r[mask]) for mask in masks]
        bootstrap[c.name]=samples
        observed[c.name]=actual
    def interval(distribution):
        return np.nanquantile(distribution,[.025,.975]).tolist()
    intervals=[]
    for group, studies in [("prospective_GBM",["GBM"]),("historical_six",[c.name for c in meta if c.name!="GBM"])]:
        sample=np.mean([bootstrap[s] for s in studies],axis=0)
        point=np.mean([observed[s] for s in studies],axis=0)
        for i,model in enumerate(models):
            for col,panel in enumerate(panels):
                for reference in dict.fromkeys([None,base,primary]):
                    if model==reference:
                        continue
                    k=mode_indices.get(reference)
                    statistic=point[i,col] if k is None else point[i,col]-point[k,col]
                    dist=sample[:,i,col] if k is None else sample[:,i,col]-sample[:,k,col]
                    intervals.append((group,panel,model,reference or "absolute",statistic,*interval(dist)))
    pd.DataFrame(intervals,columns=["evaluation","panel","model","reference","estimate","lo95","hi95"]).to_csv(REPORT/"intervals.csv",index=False)
    pd.DataFrame(individual,columns=["study","model","panel","samples","targets","spearman"]).to_csv(REPORT/"study_scores.csv",index=False)
    pd.DataFrame(per_target,columns=["study","model","target","measured","spearman","mapped"]).to_csv(REPORT/"per_target.csv.gz",index=False)
    pack.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["lock","score"])
    parser.add_argument("--selection",type=Path,default=REPORT/"selection.json")
    parser.add_argument("--probe",type=Path,default=RUN/"pretrain-probe-final"/"forecasts.npz")
    parser.add_argument("--baseline",type=Path,default=RUN/"baselines"/"forecasts.npz")
    parser.add_argument("--neural",type=Path,default=RUN/"final")
    parser.add_argument("--bundle",type=Path,default=RUN/"locked_forecasts.npz")
    parser.add_argument("--lock",type=Path,default=REPORT/"lock.json")
    args=parser.parse_args()
    (make_lock if args.stage=="lock" else score)(args)
