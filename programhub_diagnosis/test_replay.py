"""Regression tests for the historical target-offset mismatch."""
import unittest

import numpy as np
import torch

from programhub_diagnosis.replay import check_data, restore_v100_offsets, V100_DATA_SHA


class ArchivedTargetAxisTest(unittest.TestCase):
    def test_identical_weight_shape_does_not_preserve_target_binding(self):
        raw=np.ones((10,5))
        raw[:,4]=np.nan
        current=np.array([4,-1,5,6,-1])
        legacy=restore_v100_offsets(raw,np.arange(10),current,8)
        np.testing.assert_array_equal(legacy,[6,-1,5,4,-1])
        # Same embedding storage. Only its target lookup changed.
        weight=torch.arange(7,dtype=torch.float32)
        targets=np.array([0,2,3])
        torch.testing.assert_close(weight[legacy[targets]],torch.tensor([6.,5.,4.]))
        self.assertFalse(torch.equal(weight[legacy[targets]],weight[current[targets]]))

    def test_unrecoverable_binding_is_rejected(self):
        raw=np.ones((10,3))
        raw[:,0]=np.nan
        with self.assertRaisesRegex(ValueError,"seen-target axis"):
            restore_v100_offsets(raw,np.arange(10),np.array([0,1,2]),8)

    def test_legacy_checkpoint_cannot_silently_use_sorted_layout(self):
        contract={"sources":{"file_sha256":{"metacompass/metabolic_program_data.py":V100_DATA_SHA}},
                  "data":{}}
        with self.assertRaisesRegex(ValueError,"archived V100 target-offset layout"):
            check_data(object(),contract)


if __name__=="__main__":
    unittest.main()
