"""Protect fold leakage, feature ablations and paired-bootstrap QWK."""
import unittest
import numpy as np
import pandas as pd
from evaluate import qwk
from src.finalization import fast_qwk, remove_overlap, MaskedFeatures


class FinalizationTests(unittest.TestCase):
    def test_fast_qwk_matches_official(self):
        rng = np.random.default_rng(71)
        for n in (11, 103, 2841):
            a, b = rng.integers(1, 6, (2, n))
            self.assertAlmostEqual(fast_qwk(a, b), qwk(a, b), places=12)

    def test_duplicate_removal_before_fold_fit(self):
        train = pd.DataFrame({'text': ['synthetic A', 'synthetic B', 'synthetic B']})
        val = pd.DataFrame({'text': ['synthetic B']})
        clean, n = remove_overlap(train, val)
        self.assertEqual(n, 2)
        self.assertEqual(clean.text.tolist(), ['synthetic A'])

    def test_mask_preserves_dimensions_and_other_columns(self):
        class Synthetic:
            def transform(self, frame):
                return np.ones((2, 3)), np.ones((2, 5))
        X, Z = MaskedFeatures(Synthetic(), [-2, -1]).transform(None)
        self.assertEqual(Z.shape, (2, 5))
        np.testing.assert_array_equal(Z[:, :3], 1)
        np.testing.assert_array_equal(Z[:, 3:], 0)
        self.assertEqual(X.shape, (2, 3))
