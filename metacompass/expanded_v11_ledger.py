"""Apply evidence-backed v1.1 decisions to the complete v1.0 candidate ledger."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from metacompass.expanded_registry import csv_write
from metacompass.v71_data import json_write


def update(parent, decisions, output, academic, revision="v1.1"):
    with (parent / "Dataset_Manifest_v4.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        table = {row["id"]: row for row in reader}
    manifest = json.loads((parent / "Dataset_Manifest_v4.json").read_text())
    records = {row["id"]: row for row in manifest["records"]}
    if set(table) != set(records):
        raise ValueError("Parent manifest formats differ in coverage")
    if not academic:
        for rid, row in table.items():
            if row["admission_scope"].startswith("B academic"):
                status = {"admitted": False, "state": "admitted_in_academic_overlay_only"}
                row.update(status)
                records[rid].update(status)
    for decision in json.loads(decisions.read_text()):
        rid = decision["id"]
        if rid not in records:
            for field in ("name", "accession_canonical", "research_sources"):
                if not decision.get(field):
                    raise ValueError(f"New manifest record lacks {field}: {rid}")
            record = records[rid] = {"id": rid, "record_type": "original-study-or-release", "children": [],
                                     "claims": [], "research_sources": []}
            table[rid] = {"id": rid, "record_type": record["record_type"], "evidence_claims": 0}
            for source in decision.get("parent_ids", ()):
                children = records[source].setdefault("children", [])
                if rid not in children:
                    children.append(rid)
        row, record = table[rid], records[rid]
        scope = decision["admission_scope"]
        admitted = decision["admitted"] and (scope != "B academic-only" or academic)
        detail = decision | {"admitted": admitted, "previous_state": record.get("state")}
        if scope == "B academic-only" and not academic and decision["admitted"]:
            detail["state"] = "admitted_in_academic_overlay_only"
        public = {field: detail[field] for field in fields if field in detail}
        row.update(public)
        audit_field = revision.replace(".", "") + "_audit"
        record.update(public, **{audit_field:detail})
        if "research_sources" in public:
            record["research_sources"] = public["research_sources"].split("; ")
    rows = list(table.values())
    output.mkdir(parents=True, exist_ok=True)
    for basename in ("Dataset_Manifest_v4.csv", "coverage_ledger.csv"):
        csv_write(output / basename, fields, rows)
    json_write(output / "Dataset_Manifest_v4.json", manifest | {"records": list(records.values()), "revision": revision})
    audit_field = revision.replace(".", "") + "_audit"
    json_write(output / "coverage_summary.json", {"records": len(rows), revision.replace(".", "")+"_audited": sum(audit_field in r for r in records.values()),
               "academic_overlay": academic, "states": dict(Counter(row["state"] for row in rows)),
               "fit_or_perturbation_eligible": sum(str(row["admitted"]).lower() == "true" for row in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("parent", "decisions", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--academic", action="store_true")
    parser.add_argument("--revision", choices=("v1.1","v1.2"), default="v1.1")
    update(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
