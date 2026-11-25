"""Fetch fixed v3 inputs or regenerate their cached registries."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from data_pipeline.metabolic_v3 import json_file, prepare
from data_pipeline.metabolic_v3_extensions import audit_extensions
from metacompass.unitedmet_reference import sha256


def confirm(path, record):
    if "bytes" in record and path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected byte count in {path}")
    for algorithm in ("md5", "sha256"):
        if algorithm in record:
            with path.open("rb") as stream:
                digest=hashlib.file_digest(stream,algorithm).hexdigest()
            if digest != record[algorithm]:
                raise ValueError(f"{algorithm} verification failed for {path}")


def download(root, manifest, extensions):
    cfg=json.loads(manifest.read_text())
    for item in cfg["assets"]:
        if item["extension"] and not extensions:
            continue
        dest=root/"source"/item["path"]
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.is_file():
            temp=dest.with_name(dest.name+".v3download")
            subprocess.run(["curl","--http1.1","--fail","--location","--silent","--show-error",
                            "--retry","3","--connect-timeout","20","--max-time","1000",
                            "-o",str(temp),item["url"]], check=True)
            confirm(temp,item)
            temp.replace(dest)
        confirm(dest,item)
        print("Verified",item["path"],sha256(dest),flush=True)
    checkout=root/"author"/"UnitedMet"
    source=cfg["unitedmet_code"]
    if not checkout.exists():
        checkout.mkdir(parents=True)
        subprocess.run(["git","-C",str(checkout),"init"],check=True)
        subprocess.run(["git","-C",str(checkout),"-c","http.version=HTTP/1.1","fetch",
                        "--depth","1",source["url"],source["commit"]],check=True)
        subprocess.run(["git","-C",str(checkout),"checkout","--detach","FETCH_HEAD"],check=True)
    actual=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if actual!=source["commit"]:
        raise ValueError("Cached UnitedMet source revision differs")
    confirm(checkout/"data/MasterMapping_ccRCC.csv",{"sha256":source["mapping_sha256"]})
    print("Verified UnitedMet commit",actual,flush=True)


def registry_checksums(path):
    files=sorted(path.iterdir())
    values={f.name:sha256(f) for f in files if f.is_file() and f.name!="registry_manifest.json"}
    json_file(path/"registry_manifest.json",values)


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action",choices=("download","prepare","audit_extensions","hash_registries"))
    cmd.add_argument("--base",type=Path,default=Path("data/v3"))
    cmd.add_argument("--manifest",type=Path,default=Path("configs/metabolic_v3_sources.json"))
    cmd.add_argument("--include-extensions",action="store_true")
    args=cmd.parse_args()
    root=args.base
    if args.action=="download":
        download(root,args.manifest,args.include_extensions)
    elif args.action=="prepare":
        prepare(root/"source",root/"author/UnitedMet",root/"processed")
        registry_checksums(root/"processed")
    elif args.action=="audit_extensions":
        print(json.dumps(audit_extensions(root/"source",root/"processed",root/"converted_extensions"),indent=2))
    else:
        registry_checksums(root/"processed")


if __name__=="__main__":
    main()
