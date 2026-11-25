"""Download declared public files into an untracked cache."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(url: str, destination: Path, *, timeout: int = 60) -> tuple[int, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "MetaCOMPASS audit/2.4"})
    temp_path = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise ValueError(f"Expected HTTP 200 for a full download, received {response.status}")
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temp_path = Path(output.name)
                shutil.copyfileobj(response, output)
            receipt = (response.status, response.url)
            declared = response.headers.get("Content-Length")
            if declared and temp_path.stat().st_size != int(declared):
                raise ValueError("Incomplete download")
        if not temp_path.stat().st_size:
            raise ValueError("Empty response")
        temp_path.replace(destination)
        return receipt
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


CPGTA_UCEC_RNA_SHA256 = "155c6e370a58fda90fac9e3ee88b2d94f6074a2d2ce39eec4038ac97f3a0f077"


def fetch_ucec_rna_member(url: str, destination: Path) -> tuple[int, str]:
    """Retrieve the compressed member in Zenodo record 17366523 by pinned byte range."""
    import zlib

    first, last, archive_size = 105849592, 111957730, 633043676
    size = last - first + 1
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={first}-{last}", "Accept-Encoding": "identity",
        "User-Agent": "MetaCOMPASS audit/2.4",
    })
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{archive_size}":
            raise ValueError("Zenodo did not return the pinned ZIP member range; use the full archive")
        compressed = response.read(size + 1)
        receipt = (response.status, response.url)
    if len(compressed) != size:
        raise ValueError("Incomplete UCEC RNA member transfer")
    try:
        data = zlib.decompress(compressed, -15)
    except zlib.error as error:
        raise ValueError("Invalid compressed UCEC RNA member") from error
    if hashlib.sha256(data).hexdigest() != CPGTA_UCEC_RNA_SHA256:
        raise ValueError("Unexpected SHA-256 for UCEC RNA member")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            output.write(data)
            output.close()
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    return receipt
