import hashlib
import subprocess

from scripts import metabolic_v12_git_asset_audit as git_audit


def test_git_asset_audit_matches_content_and_lfs_pointer_in_remote_history(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "arbitrary-name").write_bytes(b"fitting metadata")
    blob = hashlib.sha256(b"fitting metadata").hexdigest()
    lfs = hashlib.sha256(b"matrix content").hexdigest()
    (tmp_path / "pointer").write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{lfs}\nsize 14\n")
    git("add", "arbitrary-name", "pointer")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "fixture")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.setattr(git_audit, "expected_assets", lambda: {"manifest": blob, "matrix": lfs})

    receipt = git_audit.audit_git(tmp_path)
    assert {(hit["asset"], hit["kind"]) for hit in receipt["matches"]} == {
        ("manifest", "blob"), ("matrix", "lfs_pointer"),
    }
    assert receipt["assay_arrays_decoded"] is False
