import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from course_benchmark.inputs import check_axes, paired_targets
from course_benchmark.metrics import Panel, bh, collapse_donors, evaluate, paired_values


def example(name="panel", study="study", size=10):
    y = np.arange(size, dtype=float)[:, None]
    return Panel(name, study, "metabolite", np.array([f"{study}_{i}" for i in range(size)]),
                 np.array(["compound"]), np.ones(1, bool), y.copy(),
                 {"Ridge": -y.copy(), "Model": y.copy()}, assay_units=True)


class MetricsTest(unittest.TestCase):
    def test_common_missing_mask_and_ties(self):
        panel = example()
        panel.values[-2] = panel.values[-3]
        panel.predictions["Model"][-1] = np.nan
        row = evaluate([panel], boot=32)["targets"]
        records = {r["method"]: r for r in row if r["endpoint"]=="all"}
        expected = spearmanr(panel.values[:-1, 0], panel.predictions["Model"][:-1, 0]).statistic
        self.assertAlmostEqual(records["Model"]["rho"], expected)
        self.assertEqual(records["Ridge"]["n"], 9)
        self.assertEqual(records["Model"]["n"], 9)

    def test_donor_minimum_and_shared_measurements_before_collapse(self):
        panel = example(size=10)
        panel.donors[:2] = "same"
        panel.predictions["Model"][1] = np.nan
        self.assertFalse(paired_values(panel)[1][1, 0])
        combined = collapse_donors(panel)
        row = np.flatnonzero(combined.donors == "same").item()
        self.assertEqual(combined.values[row, 0], 0)
        self.assertEqual(evaluate([combined], boot=0)["targets"][0]["n"], 9)
        panel.donors[:4] = "same"
        self.assertFalse(evaluate([panel], boot=0)["targets"])

    def test_study_macro_weights_studies_equally(self):
        a, b = example("a", "a", 12), example("b", "b", 9)
        b.predictions["Model"] = b.predictions["Ridge"].copy()
        report = evaluate([a,b], boot=64, extra_pairs=[("Model","Ridge")])
        main = next(r for r in report["macro"] if r["method"]=="Model" and r["endpoint"]=="all")
        contrast = next(r for r in report["contrasts"] if r["study"]=="study_macro" and r["endpoint"]=="all")
        self.assertAlmostEqual(main["mean_rho"], 0.)
        self.assertAlmostEqual(main["paired_delta"], 1.)
        np.testing.assert_allclose(main["paired_ci95"], contrast["paired_ci95"])

    def test_specimen_points_can_use_donor_bootstrap_blocks(self):
        from course_benchmark import metrics

        panel = example(size=12)
        panel.bootstrap_donors = panel.donors.copy()
        panel.bootstrap_donors[1] = panel.bootstrap_donors[0]
        original = metrics.donor_draws

        def check(clusters, studies, n, seed):
            draws, counts = original(clusters, studies, n, seed)
            np.testing.assert_array_equal(draws["panel"][:, 0], draws["panel"][:, 1])
            self.assertEqual(counts["study"], 11)
            return draws, counts

        with patch.object(metrics, "donor_draws", check):
            observed = evaluate([panel], boot=32)["targets"]
        self.assertEqual(observed[0]["n"], 12)
        self.assertEqual(observed[0]["donors"], 12)

    def test_bh_preserves_order_and_positive_fraction(self):
        np.testing.assert_allclose(bh([.04,.001,.03,.3]), [.053333333,.004,.053333333,.3])
        scores = evaluate([example()], boot=0)["macro"]
        self.assertEqual([r["positive_bh_fraction"] for r in scores], [0.,1.,0.,1.])


class AlignmentTest(unittest.TestCase):
    def test_reordered_samples_fail_even_with_same_ids(self):
        with self.assertRaisesRegex(ValueError, "sample coordinate"):
            check_axes({"sample": np.array(["a","b"])}, sample=["b","a"])

    def test_names_without_consistent_chemical_ids_do_not_join(self):
        names = np.array(["Glycine","Lactate","Kynurenine"])
        meta = pd.DataFrame({"HMDB":["HMDB000131","HMDB000190",None],
                             "KEGG":["C00037","C00022",None]}, index=names)
        xrefs = {("hmdb","hmdb131"):{"gly"}, ("kegg","c00037"):{"gly"},
                 ("hmdb","hmdb190"):{"lac"}, ("kegg","c00022"):{"pyruvate"}}
        result = paired_targets(names, np.array([5,7,9]), meta, names,
                                np.array(["gly","lac","kyn"]), xrefs)
        self.assertEqual(result, [(0,0,"gly")])


if __name__ == "__main__":
    unittest.main()
