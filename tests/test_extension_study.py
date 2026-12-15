"""Synthetic checks for the prompt split, member removal and paired bootstrap."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from evaluate import TRAITS
from extension.intervals import paired_intervals
from scripts.extension import evaluated, partition, without_continuous


def toy_frame():
    frame = pd.DataFrame({'id': np.arange(60), 'prompt_id': np.repeat(np.arange(10), 6),
                          'text': [f'예시 {j}' for j in range(60)]})
    frame['prompt'] = '주제 ' + frame.prompt_id.astype(str)
    for j, trait in enumerate(TRAITS):
        r = (np.arange(len(frame)) + j) % 5 + 1
        s = np.roll(r, 1)
        frame[trait] = (r + s) / 2
        frame[trait + '_raters'] = np.column_stack([r, s]).tolist()
    return frame


class StudyTests(unittest.TestCase):
    def test_split_excludes_whole_prompts_and_duplicate_texts(self):
        frame = toy_frame()
        a, b, c = partition(frame, 20261215)
        self.assertEqual(c.prompt.nunique(), 2)
        self.assertTrue(set(c.prompt).isdisjoint(set(a.prompt) | set(b.prompt)))
        frame.loc[[a.id.iloc[0], b.id.iloc[0]], 'text'] = c.text.iloc[0]
        frame.loc[a.id.iloc[1], 'text'] = b.text.iloc[1]
        filtered = partition(frame, 20261215)
        self.assertEqual([len(x) for x in filtered], [len(a)-2, len(b)-1, len(c)])
        for i, x in enumerate(filtered):
            for y in filtered[i+1:]:
                self.assertTrue(set(x.text).isdisjoint(y.text))

    def test_ablation_uses_only_remaining_members(self):
        gold = toy_frame()
        a = gold[TRAITS].to_numpy()
        c = a[::-1]
        model = SimpleNamespace(padded=Mock(), compact=Mock())
        model.padded.predict.return_value = a
        model.compact.predict.return_value = c
        raw, _, _ = without_continuous(gold, model, [None]*3, [None]*3)
        np.testing.assert_array_equal(raw[:, 0], a[:, 0])
        np.testing.assert_allclose(raw[:, 1], (2*a[:, 1] + c[:, 1])/3)

    def test_bootstrap_matches_independent_official_rescoring(self):
        gold = toy_frame()
        raw = gold[TRAITS].to_numpy()
        arrays = {(17, model, phase): x for phase in ('raw', 'calibrated')
                  for model, x in (('initial', np.roll(raw, 1, axis=0)), ('retained', raw))}
        output = paired_intervals(gold, arrays, [17], draws=8)
        self.assertEqual(len(output), 12)
        clusters = pd.factorize(gold.prompt_id)[0]
        rng = np.random.default_rng(20261215)
        deltas = []
        for weights in rng.multinomial(10, np.full(10, .1), size=8):
            ix = np.repeat(np.arange(len(gold)), weights[clusters])
            sample = gold.iloc[ix].reset_index(drop=True)
            sample['id'] = np.arange(len(ix))
            values = [evaluated(sample, arrays[17, m, 'calibrated'][ix])['mean']['qwk']
                      for m in ('retained', 'initial')]
            deltas.append(values[0] - values[1])
        row = next(r for r in output if r['unit'] == 'prompt' and
                   r['trait'] == 'mean' and r['phase'] == 'calibrated')
        np.testing.assert_allclose([row['lo'], row['hi']], np.percentile(deltas, [2.5, 97.5]),
                                   rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
