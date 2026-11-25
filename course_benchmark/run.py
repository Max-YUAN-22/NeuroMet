"""Build all course tables from the registered archives and the reference-only MLP."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from course_benchmark.inputs import gaze, internal, renal
from course_benchmark.metrics import evaluate


def write_table(path, rows):
    frame = pd.DataFrame(rows)
    if "paired_ci95" in frame:
        intervals = frame.pop("paired_ci95")
        frame["ci95_low"] = [None if ci is None else ci[0] for ci in intervals]
        frame["ci95_high"] = [None if ci is None else ci[1] for ci in intervals]
    if path.suffix == ".gz":
        # Gzip without a filename or timestamp makes the target table reproducible.
        path.write_bytes(gzip.compress(frame.to_csv(sep="\t", index=False, float_format="%.7g", na_rep="NA").encode(), mtime=0))
    else:
        frame.to_csv(path, sep="\t", index=False, float_format="%.7g", na_rep="NA")


def run(release, scope, artifacts, assays, author_map, gaze_release, gem, out, bootstrap):
    out.mkdir(parents=True, exist_ok=True)
    summaries = defaultdict(list)
    accounting = {}
    def score(lane, panels, n_boot, bh):
        print(f"Scoring {lane} with {n_boot} bootstrap draws", flush=True)
        print([(p.name, p.task, len(p.donors), len(p.targets)) for p in panels], flush=True)
        comparisons = [
            ("ProgramHub Multi-task", "ProgramHub Direct"),
            ("ProgramHub + Ridge residual", "ProgramHub Direct"),
            ("ProgramHub + selected residual", "ProgramHub + Ridge residual"),
            ("OmniPLE", "ProgramHub Direct"),
        ] if lane == "v12_oof" else ()
        records = evaluate(panels, boot=n_boot, infer_bh=bh, extra_pairs=comparisons)
        for scope, rows in records.items():
            summaries[scope].extend({"lane":lane, **r} for r in rows)
        return records

    main, accounting["internal_panels"] = internal(release, scope, artifacts)
    score("v12_oof", main, bootstrap, True)
    views, accounting["renal_studies"], raw, packets, source, parents = renal(artifacts, assays, author_map)
    for name, panels in views.items():
        score(f"renal_{name}", panels, 0 if name=="paper_specimen" else bootstrap,
              name!="resolved_specimen")
    views, chemistry = gaze(artifacts, gaze_release, gem, raw, packets, source, parents)
    for name, panels in views.items():
        score(f"gaze_{name}", panels, bootstrap if name.endswith("_resolved") else 0,
              not name.endswith("_resolved"))
    write_table(out/"macro.tsv", summaries["macro"])
    write_table(out/"studies.tsv", summaries["studies"])
    write_table(out/"targets.tsv.gz", summaries["targets"])
    write_table(out/"gaze_crosswalk.tsv", chemistry)
    against_ridge = [{"reference":"Ridge", **{k:v for k,v in row.items() if k not in
                      {"mean_rho","median_rho","positive_bh_fraction","studies"}}}
                     for row in summaries["studies"]+summaries["macro"] if row["method"]!="Ridge"]
    write_table(out/"pairs.tsv", against_ridge+summaries["contrasts"])
    author = []
    mlp = []
    for scope_name in ("paper_specimen","strict_donor"):
        native = artifacts/"paper-native-final"
        old = json.loads((native/"actual-run/predictions"/scope_name/"scored-once.json").read_text())
        for study, row in old.items():
            author.append({"scope":scope_name, "study":study, **row["author_fig2_censored_specimen_score"]})
            fit = json.loads((native/"course-mlp"/scope_name/study/"fit.json").read_text())
            mlp.append({"scope":scope_name, "study":study, **fit})
    (out/"native_author_metrics.json.gz").write_bytes(gzip.compress(json.dumps(author).encode(), mtime=0))
    (out/"renal_mlp_fits.json").write_text(json.dumps(mlp,indent=2)+"\n")
    accounting["bootstrap_draws"] = bootstrap
    accounting["gaze_mapped_targets_before_observation_filter"] = {
        mode:sum(r["mode"]==mode for r in chemistry) for mode in sorted(set(r["mode"] for r in chemistry))}
    (out/"accounting.json").write_text(json.dumps(accounting,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release","scope","artifacts","assays","author-map","gaze-release","gem","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    with threadpool_limits(3):
        run(**vars(parser.parse_args()))
