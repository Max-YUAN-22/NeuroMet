"""Read selected public PDC ZIP members through the documented signed URL API."""
import argparse
from io import SEEK_CUR, SEEK_END, SEEK_SET
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from data_pipeline.download import file_digest
from metacompass.expanded_cptac import api_query, json_output


class RemoteZip:
    def __init__(self, url, size):
        self.url, self.size, self.offset = url, size, 0

    def seek(self, offset, whence=SEEK_SET):
        self.offset = {SEEK_SET: 0, SEEK_CUR: self.offset, SEEK_END: self.size}[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def read(self, count=-1):
        start = self.offset
        end = self.size if count == -1 else min(self.size, start + count)
        if end <= start:
            return b""
        request = Request(self.url, headers={"Range": f"bytes={start}-{end-1}"})
        try:
            with urlopen(request, timeout=70) as response:
                expected = f"bytes {start}-{end-1}/{self.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Unexpected response to PDC byte range")
                data = response.read(end - start + 1)
        except OSError:
            raise RuntimeError("PDC signed asset range could not be read") from None
        if len(data) != end - start:
            raise ValueError("Truncated PDC byte range")
        self.offset = end
        return data


def get_members(root, accession, archive_name, names, output):
    known = json.loads((root / "api" / f"{accession}.json").read_text())
    item = next(row for row in known["filesPerStudy"] if row["file_name"] == archive_name)
    query = (f'filesPerStudy(study_id: {json.dumps(item["study_id"])}, '
             f'file_name: {json.dumps(archive_name)}, offset: 0, limit: 20) {{file_id signedUrl {{url}}}}')
    match = next(row for row in api_query(query)["filesPerStudy"] if row["file_id"] == item["file_id"])
    signed = match["signedUrl"]
    url = signed["url"] if isinstance(signed, dict) else signed[0]["url"]
    if not url.startswith("https://"):
        raise ValueError("PDC did not return an HTTPS asset")
    output.mkdir(parents=True, exist_ok=True)
    assets = {}
    known_inventory = json.loads((root / "pdc_archive_downloads.json").read_text())
    known = next(record for record in known_inventory if record["file_id"] == item["file_id"])
    index = {x["path"]: x for x in known["members"]}
    with ZipFile(RemoteZip(url, int(item["file_size"]))) as archive:
        for name in names:
            options = [x for x in archive.infolist() if not x.is_dir() and Path(x.filename).name == name]
            if len(options) != 1:
                raise ValueError(f"PDC archive member is ambiguous or missing: {name}")
            option = options[0]
            reference = index[option.filename]
            if option.file_size > 160 * 1024**2 or reference["crc32"] != f"{option.CRC:08x}":
                raise ValueError(f"Archive member exceeds scope or differs from pinned inventory: {name}")
            target = output / name
            content = archive.read(option)
            target.write_bytes(content)
            assets[name] = {"archive_member": option.filename, "size": len(content),
                            "crc32": reference["crc32"], "sha256": file_digest(target)}
    json_output(output / "selected_source_assets.json", {"pdc_study": accession, "file_id": item["file_id"],
                "archive": archive_name, "assets": assets, "license_url": "https://pdc.cancer.gov/pdc-docs/usage"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--accession", required=True)
    p.add_argument("--archive-name", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    get_members(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
