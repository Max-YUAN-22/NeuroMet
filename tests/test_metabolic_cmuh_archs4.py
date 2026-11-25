import gzip
import json

import pytest

from scripts.metabolic_cmuh_archs4 import archs4_series, geo_alias_summary


def test_archs4_requires_unique_human_gsm_records(tmp_path):
    source = tmp_path / "query.json"
    source.write_text(json.dumps({"samples": ["GSM18", "GSM19"], "species": "human", "series_count": 1}))
    assert archs4_series(source) == {"GSM18", "GSM19"}
    source.write_text(json.dumps({"samples": ["GSM18", "GSM18"], "species": "human", "series_count": 1}))
    with pytest.raises(ValueError, match="Unexpected human"):
        archs4_series(source)


def test_geo_alias_audit_detects_repeated_biosamples(tmp_path):
    soft = tmp_path / "family.soft.gz"
    text = (
        "^SERIES = GSE1\n!Series_relation = BioProject: https://ncbi.nlm.nih.gov/bioproject/PRJNA1\n"
        "^SAMPLE = GSM1\n!Sample_relation = BioSample: https://ncbi.nlm.nih.gov/biosample/SAMN1\n"
        "!Sample_relation = SRA: https://ncbi.nlm.nih.gov/sra?term=SRX1\n"
        "^SAMPLE = GSM2\n!Sample_relation = BioSample: https://ncbi.nlm.nih.gov/biosample/SAMN2\n"
        "!Sample_relation = SRA: https://ncbi.nlm.nih.gov/sra?term=SRX2\n"
    )
    with gzip.open(soft, "wt") as stream:
        stream.write(text)
    assert geo_alias_summary(soft, {"GSM1", "GSM2"}) == {
        "bioproject": "PRJNA1", "unique_biosamples": 2, "unique_sra_experiments": 2}
    with gzip.open(soft, "wt") as stream:
        stream.write(text.replace("SAMN2", "SAMN1"))
    with pytest.raises(ValueError, match="same biological"):
        geo_alias_summary(soft, {"GSM1", "GSM2"})
