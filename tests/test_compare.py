"""CPU checks for the comparison driver, not GPU correctness or speed."""
import unittest
from unittest.mock import patch

import torch

import compare


class CompareTests(unittest.TestCase):
    def setUp(self):
        cuda = patch.multiple(torch.cuda, is_available=lambda: True,
                              get_device_capability=lambda: (9, 0),
                              get_device_name=lambda: "mock")
        cuda.start()
        self.addCleanup(cuda.stop)

    def test_same_input_and_window(self):
        # Keep real layouts for the host gate; no kernels run here.
        q = torch.zeros(16384, 16, 256, dtype=torch.bfloat16)
        kv = torch.empty(16384, 2, 256, dtype=torch.bfloat16)
        idx = torch.empty(16384, 2051, dtype=torch.int32)

        def rotate(arms, repeats):
            self.assertEqual(list(arms), ["packed", "v2", "w128"])
            for name, fn in arms.items():
                self.assertEqual(fn.keywords["variant"], name)
                self.assertIs(fn.args[0], q)
                self.assertIs(fn.args[4], idx)
            return {name: [1., 3., 2.] for name in arms}

        with patch.object(compare, "inputs", return_value=(q, kv, kv, idx)), \
             patch.object(compare, "forward", return_value=q), \
             patch.object(compare, "fp32_reference", side_effect=lambda sample, *args: sample.float()), \
             patch.object(compare, "time_rotations", side_effect=rotate):
            report = compare.compare(None, 128, 3, False)
            self.assertEqual(report["operator_ms"], {"packed": 2., "v2": 2., "w128": 2.})

    def test_short_input_rejected_before_dispatch(self):
        with patch.object(compare, "inputs", return_value=(torch.empty(1),) * 4), \
             patch.object(compare, "forward") as call:
            with self.assertRaisesRegex(ValueError, "16K"):
                compare.compare(None, 64, 3, False)
            call.assert_not_called()
