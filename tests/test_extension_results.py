"""Data-free cross-checks for Tables 8–9 and Figure 2 in the Korean report."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from evaluate import TRAITS


RESULTS = Path(__file__).resolve().parents[1] / 'results'


class ExtensionReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(RESULTS / 'extension_metrics.csv').set_index(
            ['scope', 'case', 'model', 'phase', 'trait'], verify_integrity=True).sort_index()

    def test_search_matches_seed_17_and_first_followup(self):
        history = pd.read_csv(RESULTS / 'extension_search.csv').set_index('iteration')
        self.assertEqual(list(history.index), list(range(51)))
        keep = history.outcome == 'keep'
        self.assertTrue((history.loc[keep, 'guard'] == 'pass').all())
        self.assertEqual(history[keep].index[-1], 49)
        self.assertEqual(keep.sum(), 12)
        baseline = history.at[0, 'score']
        for i, row in history.iloc[1:].iterrows():
            if row.outcome == 'keep':
                self.assertGreater(row.score, baseline)
                baseline = row.score
            else:
                self.assertEqual(row.outcome, 'discard')
            self.assertAlmostEqual(row.retained_score, baseline)
        for i, model in ((0, 'initial'), (49, 'retained')):
            for trait in TRAITS:
                key = ('val', '17', model, 'calibrated', trait)
                for metric in ('qwk', 'mse'):
                    self.assertAlmostEqual(self.metrics.at[key, metric],
                                           history.at[i, f'calibrated_{trait}_{metric}'])

    def test_report_differences_and_intervals(self):
        ci = pd.read_csv(RESULTS / 'extension_intervals.csv')
        for row in ci.itertuples():
            estimate = self.metrics.at[
                ('val', 'mean', 'retained_minus_initial', row.phase, row.trait), 'qwk']
            self.assertAlmostEqual(row.delta, estimate)
            self.assertLessEqual(row.lo, estimate)
            self.assertLessEqual(estimate, row.hi)
        for split, cases in [('val', ['17', '29', '43']),
                             ('outer', ['20261215', '20261216', '20261217'])]:
            changes = []
            for case in cases:
                get = lambda name: self.metrics.loc[(split, case, name, 'calibrated', 'mean')].to_numpy()
                diff = get('retained') - get('initial')
                np.testing.assert_allclose(diff, get('retained_minus_initial'), atol=1e-12)
                changes.append(diff)
            np.testing.assert_allclose(
                np.mean(changes, axis=0),
                self.metrics.loc[(split, 'mean', 'retained_minus_initial', 'calibrated', 'mean')],
                atol=1e-12)
