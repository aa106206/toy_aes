"""Check published aggregates and the official feature settings without student data."""
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.features import Features
from scripts.reproduce import check_frozen, sha


ROOT = Path(__file__).resolve().parents[1]
TRAITS = ('expression_2', 'content_2')


class ReportTests(unittest.TestCase):
    def test_frozen_file_change_blocks_evaluation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.json'
            path.write_text('{}')
            manifest = {'phase': 'FROZEN_PRE_TEST', 'files_sha256': {str(path): sha(path)}}
            check_frozen(manifest)
            path.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
                check_frozen(manifest)
            with self.assertRaisesRegex(ValueError, 'frozen training manifest'):
                check_frozen({'phase': 'TRAINING'})

    def test_official_results(self):
        models = ('constant', 'surface', 'tfidf', 'final')
        subsets = ('all', 'seen', 'unseen')
        table = pd.read_csv(ROOT / 'results/test_metrics.csv')
        rows = table.set_index(['model', 'subset', 'trait'])
        self.assertTrue(rows.index.is_unique)
        self.assertEqual(set(rows.index), set(product(models, subsets, TRAITS)))
        for key, row in rows.iterrows():
            with self.subTest(key=key):
                self.assertTrue(-1 <= row.qwk_lo <= row.qwk <= row.qwk_hi <= 1)
                self.assertTrue(0 <= row.mse <= 16)
                self.assertTrue(0 <= row.exact <= 1)
                self.assertTrue(-1 <= row.human <= 1)
                _, subset, trait = key
                self.assertAlmostEqual(row.human, rows.at[('final', subset, trait), 'human'])

        # MSE and exact are averages over essays. Kappa cannot be pooled this way.
        for model, trait, metric in product(models, TRAITS, ('mse', 'exact')):
            with self.subTest(model=model, trait=trait, metric=metric):
                seen = rows.at[(model, 'seen', trait), metric]
                unseen = rows.at[(model, 'unseen', trait), metric]
                pooled = (3550 * seen + 450 * unseen) / 4000
                self.assertAlmostEqual(rows.at[(model, 'all', trait), metric], pooled, places=10)

    def test_official_features_ignore_labels_and_keep_train_statistics(self):
        cfg = json.loads((ROOT / 'configs/current.json').read_text(encoding='utf-8'))
        features = Features(cfg['features'])
        # Each token occurs in seven rows, enough for the original min_df and SVD.
        train = pd.DataFrame({
            'text': [' '.join(f'항목{(i + j) % 96:02d}' for j in range(7)) for i in range(96)],
            'prompt': ['항목00 항목01'] * 96,
            'keywords': [['항목00', '항목50']] * 96,
        })
        features.fit_transform(train)
        vocab = features.vec.vocabulary_.copy()
        idf = features.vec.idf_.copy()
        components = features.svd.components_.copy()
        mean = features.scaler.mean_.copy()
        scale = features.scaler.scale_.copy()

        val = train.iloc[:8].copy()
        val['text'] += ' 검증전용'
        val = val.assign(id=range(8), prompt_id='A', unseen=False)
        changed = val.assign(id=range(8, 16), prompt_id='B', unseen=True)
        for trait in TRAITS:
            val[trait], changed[trait] = 1, 5
            val[trait + '_raters'] = [[1, 1]] * len(val)
            changed[trait + '_raters'] = [[5, 5]] * len(val)

        x, z = features.transform(val)
        other_x, other_z = features.transform(changed)
        self.assertEqual((x != other_x).nnz, 0)
        np.testing.assert_array_equal(z, other_z)
        self.assertEqual(vocab, features.vec.vocabulary_)
        np.testing.assert_array_equal(idf, features.vec.idf_)
        np.testing.assert_array_equal(components, features.svd.components_)
        np.testing.assert_array_equal(mean, features.scaler.mean_)
        np.testing.assert_array_equal(scale, features.scaler.scale_)
