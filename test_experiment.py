import unittest

import torch

from experiment import measure, ring, train


class ExperimentTests(unittest.TestCase):
    def test_balanced_and_collapsed(self):
        balanced = measure(ring())
        self.assertEqual(balanced["covered"], 8)
        self.assertEqual(balanced["total_variation"], 0)
        collapsed = measure(ring()[:1].repeat(8, 1))
        self.assertEqual(collapsed["covered"], 1)
        self.assertEqual(collapsed["total_variation"], .875)

    def test_coverage_alone_hides_misses(self):
        result = measure(torch.cat((ring(), torch.zeros(992, 2))))
        self.assertEqual(result["covered"], 8)
        self.assertEqual(result["at_least_one_percent"], 0)
        self.assertEqual(result["outside"], .992)
        self.assertEqual(result["total_variation"], .992)

    def test_invalid_samples(self):
        for bad in (torch.empty(0, 2), torch.zeros(2, 3), torch.tensor([[float("nan"), 1.]])):
            with self.assertRaises(ValueError):
                measure(bad)

    def test_paired_training_is_repeatable(self):
        torch.set_num_threads(1)
        for mode in ("normal", "mixture"):
            a, b = train(17, mode, 3), train(17, mode, 3)
            self.assertEqual(tuple(a.shape), (2000, 2))
            torch.testing.assert_close(a, b, atol=0, rtol=0)
