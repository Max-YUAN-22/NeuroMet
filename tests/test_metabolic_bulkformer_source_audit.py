import pytest

from scripts.metabolic_bulkformer_source_audit import source_partition


def test_source_bounds_respect_the_whole_validation_budget():
    card = ("The corpus contains 1,000 profiles after source processing: "
            "900 ARCHS4, 10 DiSignAtlas, 60 GDC and 30 GTEx.")
    split = {"train_samples": 980, "id_validation_samples": 12, "ood_validation_samples": 8}
    bounds = source_partition(card, split)["conditional_training_count_bounds_by_source"]
    assert bounds == {"ARCHS4": [880, 900], "DiSignAtlas": [0, 10], "GDC": [40, 60], "GTEx": [10, 30]}

    with pytest.raises(ValueError, match="Corpus and split sizes disagree"):
        source_partition(card, {**split, "train_samples": 981})
