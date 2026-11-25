"""Find original fitting replay inputs by content in the cloned GitHub refs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryFile

from metacompass.metabolic_v12_input_audit import evidence


def expected_assets():
    archive, formal, protected = evidence()
    frozen = archive["frozen_sources"]
    return {
        "scope_contract": formal["scope_sha256"], "target_strata": formal["strata_sha256"],
        "prepared_manifest": formal["manifest_sha256"], "donor_split": formal["split_sha256"],
        "prepared_rna": formal["bulk_sha256"], "protected_registry": protected,
        "historical_embedding_cache": frozen["feature_sha256"], "historical_embedding_input": frozen["input_sha256"],
        **{name: panel["assay_sha256"] for name, panel in formal["panels"].items()},
    }


def audit_git(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    refs = git("for-each-ref", "--format=%(refname) %(objectname)", "refs/remotes/origin")
    if not refs:
        raise ValueError("No cloned GitHub origin refs are available to inspect")
    objects = git("rev-list", "--objects", "--no-object-names", "--remotes=origin")
    assets = expected_assets()
    checks = {digest: name for name, digest in assets.items()}
    counts, matches = Counter(), []
    with TemporaryFile() as request:
        request.write(objects)
        request.seek(0)
        with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=request,
                              stdout=subprocess.PIPE) as proc, proc.stdout as stream:
            for _ in objects.splitlines():
                object_id, kind, length = stream.readline().decode().split()
                counts[kind] += 1
                remaining = int(length)
                digest = hashlib.sha256()
                head = stream.read(min(remaining, 256))
                remaining -= len(head)
                digest.update(head)
                while remaining:
                    payload = stream.read(min(remaining, 1024 * 1024))
                    if not payload:
                        raise ValueError("Git object stream ended early")
                    digest.update(payload)
                    remaining -= len(payload)
                if stream.read(1) != b"\n":
                    raise ValueError("Git object stream lacks its expected boundary")
                if kind == "blob" and digest.hexdigest() in checks:
                    matches.append({"asset": checks[digest.hexdigest()], "git_object": object_id, "kind": "blob"})
                if kind == "blob" and head.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                    pointer = re.search(rb"(?m)^oid sha256:([0-9a-f]{64})$", head)
                    if pointer and (oid := pointer[1].decode()) in checks:
                        matches.append({"asset": checks[oid], "git_object": object_id, "kind": "lfs_pointer"})
            if proc.wait():
                raise ValueError("Git object walk failed")
    return {"ref_snapshot_sha256": hashlib.sha256(refs).hexdigest(), "ref_count": len(refs.splitlines()),
            "object_counts": dict(counts), "expected_fingerprints": assets, "matches": matches,
            "assay_arrays_decoded": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit_git(args.repo)
    with args.out.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
