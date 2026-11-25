"""Admit ETH's CC BY CCL180 direct MS1 intensities with exact injection identity."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import warnings
import zlib
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_pipeline.download import file_digest
from metacompass.expanded_v11_cell_lines import write_packet
from metacompass.v71_data import json_write


MEMBER = "PrimaryAnalysis/metabolomics_180CCL.mzTab"
ZIP_MD5 = "7a4b30afb93e7dae21455c251e4f2afd"
MEMBER_SHA256 = "5fea3765dcb683c3b0fb5371af8eb298e8352fbc2f4b9c23bea4ff1be126ac97"
SOURCE = "https://doi.org/10.3929/ethz-b-000511784"
FILES = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/c3737fa0-7e05-4749-b4a2-af4df64ed054"


def recover_member(source, fragments):
    if len(fragments) == 1:
        with fragments[0].open("rb") as handle:
            if hashlib.file_digest(handle, "md5").hexdigest() != ZIP_MD5:
                raise ValueError("The ETH release did not match its bitstream checksum")
        with ZipFile(fragments[0]) as archive:
            data = archive.read(MEMBER)
    else:
        # Published ZIP's first local member carries its own compression method and CRC.
        # This path only accepts the exact byte ranges for this first member.
        b = b"".join(p.read_bytes() for p in fragments)
        signature, _, flags, method, _, _, crc, compressed, size, n, x = struct.unpack_from("<IHHHHHIIIHH", b)
        prefix = 30+n+x
        if (signature != 0x04034B50 or flags != 0 or method != 8 or b[30:30+n].decode() != MEMBER
                or prefix+compressed > len(b)):
            raise ValueError("Incomplete or unexpected ETH ZIP member")
        data = zlib.decompress(b[prefix:prefix+compressed], -15)
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError("ETH member differs from the publisher's ZIP CRC and length")
    if hashlib.sha256(data).hexdigest() != MEMBER_SHA256:
        raise ValueError("The extracted ETH mzTab differs from the pinned release")
    source.write_bytes(data)


def parse_mztab(path):
    if file_digest(path) != MEMBER_SHA256:
        raise ValueError("ETH mzTab must match the independently verified exact member")
    metadata, fields, rows = {}, [], []
    with path.open() as handle:
        for line in handle:
            cells = line.rstrip("\r\n").split("\t")
            if cells[0] == "MTD" and len(cells) == 3:
                metadata[cells[1]] = cells[2]
            elif cells[0] == "SFH":
                fields = cells
            elif cells[0] == "SMF":
                rows.append(cells)
    first = fields.index("abundance_assay[1]")
    if not rows or any(len(r) != len(fields)+1 or r[first] for r in rows):
        raise ValueError("Unexpected data in the publisher's extra empty tab before intensities")
    matrix = pd.DataFrame([r[:first]+r[first+1:] for r in rows], columns=fields)
    matrix["SMF_ID"] = matrix.SMF_ID.astype(int)
    matrix = matrix.set_index("SMF_ID", verify_integrity=True)
    names = [k for k in matrix if re.fullmatch(r"abundance_assay\[\d+\]", k)]
    codes, samples = {}, {}
    for k in names:
        assay = k.removeprefix("abundance_")
        code = metadata[metadata[assay+"-ms_run_ref"]+"-location"].removeprefix("file:///")
        if code in codes:
            raise ValueError("Ambiguous physical MS run accession")
        codes[code] = k
        samples[code] = metadata[metadata[assay+"-sample_ref"]]
    if "MS1 feature maximum intensity" not in metadata["small_molecule-quantification_unit"]:
        raise ValueError("Unexpected measure in ETH dataset")
    return matrix, codes, samples


def admit(mztab, review, injections_workbook, ion_descriptors, ethz_page, out):
    os.umask(0o077)
    page = ethz_page.read_text()
    if "Creative Commons Attribution 4.0 International" not in page or "PrimaryAnalysis.zip" not in page:
        raise ValueError("The ETH dataset's archive and data licence must be documented")
    out.mkdir(parents=True, exist_ok=True)
    matrix, codes, samples = parse_mztab(mztab)
    injections = pd.read_excel(injections_workbook, "injections").set_index("dsIdx", verify_integrity=True)
    with np.load(review, allow_pickle=False) as file:
        data = {k:file[k] for k in ("source_rows", "profiles", "donors", "rna_source", "rna", "genes", "rows",
                                    "features", "assay_conditions", "proposed_split")}
    # Old workbook contributes only source identity and QC, not concentration or intensity labels.
    q = injections.loc[[int(s.split(" / ",1)[0]) for s in data["source_rows"]]]
    ions = [int(s.removeprefix("ion:")) for s in data["features"]]
    annotation = pd.read_csv(ion_descriptors).set_index("feature", verify_integrity=True).loc[data["features"]].copy()
    if (not np.allclose(matrix.loc[ions, "exp_mass_to_charge"].astype(float), annotation.ionMz, atol=5.1e-5, rtol=0)
            or any(code not in codes or samples[code] != name for code, name in zip(q.dsCode, q.dsSampleName, strict=True))
            or not q.dsActive.all()):
        raise ValueError("ETH source features or accession/sample-level pairing disagrees with the active assay registry")
    raw = matrix.loc[ions, [codes[code] for code in q.dsCode]].replace({"null":np.nan, "":np.nan})
    y = raw.apply(pd.to_numeric, errors="raise").to_numpy(np.float32).T
    y[~np.isfinite(y) | (y<=0)] = np.nan
    stamp = pd.DataFrame({"profile":data["profiles"], "culture":q.dsSampleName.to_numpy(),
                          "medium":data["assay_conditions"], "source":data["rna_source"]})
    result = {}
    measured_total = int(np.isfinite(y).sum())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        for edition in ("core","academic"):
            chosen = stamp.medium.eq("Medium1")
            if edition == "core":
                chosen &= stamp.source.eq("DepMap_24Q2")
            keep, after, retained = [], [], []
            for p, subset in stamp.loc[chosen].groupby("profile"):
                reps = [np.nanmedian(y[c.index], axis=0) for _, c in subset.groupby("culture")]
                if len(reps) < 2:
                    continue
                index = subset.index[0]
                if len(set(data["donors"][subset.index])) != 1 or not np.array_equal(
                        data["rna"][subset.index], np.broadcast_to(data["rna"][index], (len(subset), len(data["genes"]))),
                        equal_nan=True):
                    raise ValueError("A proposed assay profile disagrees on RNA or donor identity")
                keep.append(index)
                after.append(np.nanmedian(reps, axis=0))
                retained.append({"biological_cultures": len(reps), "active_injections": len(subset)})
            idx, y_final = np.asarray(keep), np.asarray(after, dtype=np.float32)
            if len(idx) < 8 or not np.isfinite(y_final).any(1).all():
                raise ValueError("Not enough attached biological replicates in this edition")
            dest = out / f"packets-{edition}"
            dest.mkdir(exist_ok=True)
            path = dest / "Cherkaoui_Medium1_FIA.npz"
            allow = {"stage":"A5","tier":"A" if edition == "core" else "B", "role":"fit","task":"abundance",
                     "endpoint":"metabolite_abundance","assay_type":"untargeted_FIA_MS1",
                     "source":SOURCE,"rna_unit":"log2_TPM_plus_1","label_unit":"MS1 feature maximum intensity",
                     "imputation":"none","measured":True,"uses_registered_rna":bool((data["rows"][idx]>=0).any()),
                     "identity_evidence":"Original raw acquisition identifier plus source culture identity and authenticated Cellosaurus/DepMap donor. Masked until positive author signal. Two or more measured cultures per RNA profile. Same author-defined Medium1 only.",
                     "license_evidence":{"ethz_release":SOURCE,"archive_metadata":FILES,
                                         "license":"https://creativecommons.org/licenses/by/4.0/",
                                         "RNA":"DepMap 24Q2 CC BY 4.0" if edition=="core" else "DepMap 24Q2 and internal-academic Cell Model Passports terms"},
                     "original_measurement_sha256":file_digest(mztab),
                     "pairing_scope":"Independent RNA and cellular peak assay on authenticated cell-line identity, distinct passages possible."}
            write_packet(path, {"rna":data["rna"][idx], "genes":data["genes"], "profiles":data["profiles"][idx],
                                "donors":data["donors"][idx], "reuse_rna":data["rows"][idx]>=0,
                                "features":data["features"],"targets":y_final}, allow)
            annotation["identity_status"] = "putative only"
            annotation["canonical_id"] = ""
            annotation["annotation_level"] = "putative exact-mass assignment"
            annotation.to_csv(path.with_suffix(".features.tsv"), sep="\t", index=True, lineterminator="\n")
            result[edition] = {"profiles":len(idx),"donors":len(set(data["donors"][idx])),
                               "ions":len(data["features"]),"finite_values":int(np.isfinite(y_final).sum()),
                               "fitting_profiles":int((data["proposed_split"][idx]=="fitting").sum()),
                               "fitting_values":int(np.isfinite(y_final[data["proposed_split"][idx]=="fitting"]).sum()),
                               "retained_cultures":sum(r["biological_cultures"] for r in retained),
                               "retained_injections":sum(r["active_injections"] for r in retained),
                               "RNA_sources":dict(Counter(data["rna_source"][idx])),
                               "packet_sha256":file_digest(path)}
    json_write(out / "ethz_admission.json", {"source":SOURCE,"bitstream":FILES,"license":"CC BY 4.0",
               "source_size":{"active_MS1_injections":len(codes),"unresolved_injections_in_pair_candidates":0,
                              "verified_candidate_injections":len(q),"measured_values_from_verified_injections":measured_total},
               "mzTab_verified_sha256":file_digest(mztab),"schema_fix":"One entirely empty untitled column preceding the exact abundance block",
               "released_medium":"Medium1","editions":result})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("mztab", "review", "injections-workbook", "ion-descriptors", "ethz-page", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--source-fragments", type=Path, nargs="+")
    a = vars(p.parse_args())
    fragments = a.pop("source_fragments")
    if fragments:
        recover_member(a["mztab"], fragments)
    print(admit(**a))


if __name__ == "__main__":
    main()
