"""Synthetic checks for the two character contexts and raw-score combination."""
import contextlib
import io
import pickle
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from evaluate import TRAITS
from extension.features import Features
from extension.neural import Network
from extension.train import PairedNetwork, calibrate, fit, member_diagnostics, predict


class EnsembleTests(unittest.TestCase):
    def test_cross_word_offsets_follow_mask_and_exclude_mixed_contexts(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=2, surface=False,
                   mask_prompt_phrases=True, mask_prompt_svd=True, presence_skip=True)
        frame = pd.DataFrame(dict(text=['가 나\t다 라', '가나다라', '가 나 가나', 'A  B다', ''],
                                  prompt=['나 다', '', '', '', '']))
        base, dense = Features(cfg).fit_transform(frame)
        f = Features(dict(cfg, cross_word_offsets=True))
        x, z = f.fit_transform(frame)
        v = f.vec.vocabulary_
        width = len(v)
        self.assertEqual(x.format, 'csr')
        self.assertEqual(x.shape, (len(frame), 2 * width))
        self.assertEqual((x[:, :width] - base).nnz, 0)
        np.testing.assert_allclose(z, dense)
        extra = x[:, width:]
        for term in ('가나', '가나다', '다라', '나다라'):
            self.assertGreater(extra[0, v[term]], 0)
            self.assertEqual(extra[0, v[term]], base[0, v[term]])
        self.assertEqual(extra[0, v['나다']], 0)  # Masked by the prompt.
        self.assertEqual(extra[0, v['가']], 0)
        self.assertEqual(extra[1].nnz, 0)
        self.assertEqual(extra[2, v['가나']], 0)  # Also occurs intact.
        self.assertGreater(extra[3, v['ab']], 0)
        self.assertEqual(extra[4].nnz, 0)
        replay = pickle.loads(pickle.dumps(f))
        self.assertEqual((replay.transform(frame)[0] - x).nnz, 0)
        unseen = pd.DataFrame(dict(text=['가 나 Ω', '가나'], prompt=['새 질문'] * 2,
                                   id=['a', 'b'], content_2=[1., 5.]))
        u, _ = replay.transform(unseen)
        single, _ = replay.transform(unseen[['text', 'prompt']].iloc[:1])
        self.assertEqual((u[:1] - single).nnz, 0)
        self.assertGreater(u[0, width + v['가나']], 0)
        self.assertEqual(u[1, width + v['가나']], 0)
        self.assertNotIn('ω', replay.vec.vocabulary_)

        # Check the new coordinates through the existing regularized skip.
        net = Network(x.shape[1], z.shape[1], dict(hidden=2, loss='mse', l2=.001),
                      [3., 3.], dtype=np.float64)
        key = (width + v['가나'], 1)
        x, z = x.astype(float), z.astype(float)
        target = np.ones((len(frame), 2))
        net.p['ws'][key] = .2
        _, grad = net.loss_grads(x, z, target)
        losses = []
        for step in (1e-6, -1e-6):
            net.p['ws'][key] = .2 + step
            losses.append(net.loss_grads(x, z, target)[0])
        self.assertAlmostEqual(grad['ws'][key], (losses[0] - losses[1]) / 2e-6, places=7)

    def test_masked_svd_uses_training_frequencies_before_presence_weighting(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=2, surface=False,
                   mask_prompt_phrases=True, presence_skip=True)
        frame = pd.DataFrame(dict(text=['가 나 가 나 가 다', '가나다', '라 마 다', '마바바'],
                                  prompt=['가나', '나다', '라마', '']))
        original = Features(cfg)
        skip, unmasked_z = original.fit_transform(frame)
        f = Features(dict(cfg, mask_prompt_svd=True))
        x, z = f.fit_transform(frame)
        self.assertEqual((x - skip).nnz, 0)
        self.assertFalse(np.allclose(z, unmasked_z))
        # Explicitly build the frequency-weighted reference, bypassing the skip.
        reference = Features(cfg)
        counts = reference.vec.fit_transform(frame.text)
        masked = reference._mask_prompt(frame, counts)
        self.assertGreater((masked - x).nnz, 0)
        expected = reference.scaler.fit_transform(reference.svd.fit_transform(masked))
        np.testing.assert_allclose(z, expected, atol=1e-5)
        restored = pickle.loads(pickle.dumps(f))
        np.testing.assert_allclose(restored.transform(frame)[1], z, atol=1e-5)
        unseen = pd.DataFrame(dict(text=['가나다', '가나다'], prompt=['가 나 Ω', 'Ω'],
                                   id=['a', 'b'], content_2=[1., 5.]))
        _, new_z = restored.transform(unseen)
        self.assertFalse(np.allclose(new_z[0], new_z[1]))
        self.assertNotIn('ω', restored.vec.vocabulary_)
        for i in range(2):
            row = unseen[['text', 'prompt']].iloc[[i]]
            np.testing.assert_allclose(restored.transform(row)[1], new_z[[i]], atol=1e-5)
        np.testing.assert_array_equal(restored.svd.components_, f.svd.components_)

    def test_presence_skip_keeps_masked_norm_and_dense_frequency(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=2, surface=False,
                   mask_prompt_phrases=True)
        frame = pd.DataFrame(dict(text=['가 가 가 나 다', '가 나', '가 다', '라 마'],
                                  prompt=['나 다', '', '', '']))
        plain = Features(cfg)
        original, dense = plain.fit_transform(frame)
        f = Features(dict(cfg, presence_skip=True))
        x, z = f.fit_transform(frame)
        self.assertTrue(issparse(x))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(z, dense, atol=1e-6)
        np.testing.assert_allclose(x.multiply(x).sum(axis=1),
                                   original.multiply(original).sum(axis=1), atol=1e-6)
        self.assertLess(float(x[0].multiply(x[0]).sum()), 1.)
        v = f.vec.vocabulary_
        self.assertEqual(x[0, v['나다']], 0.)
        a, b = v['가'], v['나']
        self.assertAlmostEqual(x[0, a] / x[0, b], f.vec.idf_[a] / f.vec.idf_[b], places=6)
        self.assertGreater(original[0, a] / original[0, b], x[0, a] / x[0, b])
        replay = pickle.loads(pickle.dumps(f))
        self.assertEqual((x - replay.transform(frame)[0]).nnz, 0)
        unseen = pd.DataFrame(dict(text=['가 가 나', 'Ω'], prompt=['새 질문', '새 질문'],
                                   id=['x', 'y'], content_2=[1, 5]))
        new, _ = replay.transform(unseen)
        self.assertEqual(new[1].nnz, 0)
        self.assertGreater(new[0, v['가나']], 0.)
        self.assertNotIn('ω', replay.vec.vocabulary_)
        single, _ = replay.transform(unseen[['text', 'prompt']].iloc[:1])
        self.assertEqual((new[:1] - single).nnz, 0)
        np.testing.assert_array_equal(f.vec.idf_, replay.vec.idf_)

    def test_prompt_mask_preserves_unigrams_nonmatches_and_unmasked_svd(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=2, surface=False)
        frame = pd.DataFrame(dict(text=['가 나 다 라', '가나다라', '다라마', '바 가나'],
                                  prompt=['가나 다 가나다', '무관', '', '바가']))
        plain = Features(cfg)
        masked = Features(dict(cfg, mask_prompt_phrases=True))
        original, dense = plain.fit_transform(frame)
        x, z = masked.fit_transform(frame)
        self.assertEqual(plain.vec.vocabulary_, masked.vec.vocabulary_)
        np.testing.assert_allclose(z, dense)
        self.assertTrue(issparse(x))
        v = masked.vec.vocabulary_
        for term in ('가나', '나다', '가나다'):
            self.assertGreater(original[0, v[term]], 0)
            self.assertEqual(x[0, v[term]], 0)
        for term in ('가', '나', '다', '다라', '나다라'):
            self.assertEqual(x[0, v[term]], original[0, v[term]])
        self.assertEqual((x[1:3] - original[1:3]).nnz, 0)
        self.assertEqual((x - masked.transform(frame)[0]).nnz, 0)
        restored = pickle.loads(pickle.dumps(masked))
        unseen = frame.iloc[:2].copy()
        unseen['prompt'] = ['다 라Ω', '가나']
        unseen['content_2'] = [1, 5]
        unseen['id'] = ['a', 'b']
        new_x, new_z = restored.transform(unseen)
        self.assertNotIn('Ω'.lower(), restored.vec.vocabulary_)
        self.assertEqual(new_x[0, v['다라']], 0)
        self.assertGreater(new_x[1, v['다라']], 0)
        np.testing.assert_allclose(new_z, plain.transform(unseen)[1])
        replay = restored.transform(unseen[['text', 'prompt']].iloc[::-1])[0]
        self.assertEqual((new_x - replay[::-1]).nnz, 0)
        self.assertEqual((new_x[:1] - restored.transform(unseen.iloc[:1])[0]).nnz, 0)

    def test_compact_lexical_view_keeps_original_surface_and_train_vocabulary(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=0, surface=True, relations=False)
        f = Features(cfg)
        frame = pd.DataFrame({'text': ['가 나\t다', '가나다', '라 마A']})
        x, z = f.fit_transform(frame)
        self.assertTrue(issparse(x))
        self.assertIn('가나다', f.vec.vocabulary_)
        self.assertIn('마a', f.vec.vocabulary_)
        self.assertEqual((x[0] - x[1]).nnz, 0)
        self.assertFalse(np.array_equal(z[0], z[1]))
        replay, dense = f.transform(frame)
        np.testing.assert_allclose((x - replay).data, 0, atol=1e-6)
        np.testing.assert_allclose(z, dense, atol=1e-6)
        f.transform(pd.DataFrame({'text': ['무 관'] }))
        self.assertNotIn('무관', f.vec.vocabulary_)

    def test_fixed_raw_average_and_half_up_disagreement(self):
        a = np.array([[0., 2.5], [6., 1.5]])
        b = np.array([[3., 1.], [3., 3.]])
        np.testing.assert_allclose(PairedNetwork.combine(a, b), [[1., 2.], [5., 2.]])
        c = np.array([[9., 6.], [-2., 0.]])
        np.testing.assert_allclose(PairedNetwork.combine(a, b, c), [[1., 3.], [5., 1.5]])
        val = pd.DataFrame({TRAITS[0]: [1., 4.], TRAITS[1]: [3., 2.]})
        stats = member_diagnostics(val, a, b)
        self.assertEqual(stats[TRAITS[1]]['rounded_disagreement'], 1.)
        self.assertAlmostEqual(stats[TRAITS[0]]['residual_correlation'], -1.)

    def test_independent_sparse_views_and_reusable_calibrated_bundle(self):
        train = pd.DataFrame(dict(
            text=['가 나', '가 나 다', '나 라', '다 라', '가 마', '마 바'],
            prompt=['하늘'] * 3 + ['바다'] * 3, keywords=[['가']] * 6,
            id=list('abcdef'), expression_2=[1, 2, 5, 4, 3, 2], content_2=[4, 2, 3, 1, 5, 1]))
        for trait in TRAITS:
            train[trait + '_raters'] = [[y, y] for y in train[trait]]
        val = train.iloc[:3].copy()
        val['text'] = ['가 나 Ω', '다 라', '마 가']
        val['prompt'] = '새 질문'
        cfg = dict(seed=17, continuous_ensemble=True, calibration=True,
                   features=dict(analyzer='char_wb', ngram_min=1, ngram_max=3, min_df=1,
                                 max_features=100, svd=2, surface=True, relations=False,
                                 unusual_spacing=True, topic_breadth=True),
                   model=dict(hidden=4, loss='mse', lr=.003, l2=.0001, epochs=2,
                              ordinal_weight=.2, batch_size=3, patience=2))
        with contextlib.redirect_stdout(io.StringIO()):
            pred, bundle = fit(train, val, cfg)
        self.assertEqual([row['member'] for row in bundle['curve']], ['char_wb']*2 + ['char']*2)
        restored = pickle.loads(pickle.dumps(bundle))
        features, model = restored['features'], restored['model']
        self.assertIn('가 나', features.continuous.vec.vocabulary_)
        self.assertNotIn('가 나', features.padded.vec.vocabulary_)
        stripped = val[['text', 'prompt', 'keywords']].copy()
        X, Z = features.transform(stripped)
        for i, member in enumerate((features.padded, features.continuous)):
            self.assertTrue(issparse(X[i]))
            self.assertFalse(any('ω' in k for k in member.vec.vocabulary_))
            np.testing.assert_array_equal(Z[i][:, -2:], 0)
        raw = (2 * model.padded.predict(X[0], Z[0]) + model.continuous.predict(X[1], Z[1])) / 3
        np.testing.assert_allclose(calibrate(raw, restored['calibration']), pred[TRAITS])
        stripped['id'] = list('xyz')
        replay = predict(restored, stripped.iloc[::-1])
        np.testing.assert_allclose(replay[TRAITS].iloc[::-1], pred[TRAITS], atol=1e-6)

        with contextlib.redirect_stdout(io.StringIO()):
            triple, bundle = fit(train, val, dict(cfg, compact_specificity=True,
                                                 compact_cross_word_offsets=True,
                                                 compact_prompt_numbers=True,
                                                 padded_distinct_spacing=True,
                                                 compact_presence_skip=True,
                                                 compact_mask_prompt_svd=True,
                                                 compact_mask_prompt_phrases=True))
        self.assertEqual([r['member'] for r in bundle['curve'][-2:]], ['compact'] * 2)
        restored = pickle.loads(pickle.dumps(bundle))
        features, model = restored['features'], restored['model']
        self.assertTrue(features.padded.cfg['distinct_spacing'])
        self.assertFalse(features.continuous.cfg.get('distinct_spacing'))
        self.assertFalse(features.compact.cfg.get('distinct_spacing'))
        self.assertTrue(features.compact.cfg['mask_prompt_phrases'])
        self.assertTrue(features.compact.cfg['mask_prompt_svd'])
        self.assertTrue(features.compact.cfg['presence_skip'])
        self.assertTrue(features.compact.cfg['cross_word_offsets'])
        self.assertTrue(features.compact.cfg['prompt_numbers'])
        self.assertEqual(model.compact.p['w_topics'].size, 3)
        for other in (features.padded, features.continuous):
            self.assertFalse(other.cfg.get('cross_word_offsets'))
            self.assertFalse(other.cfg.get('prompt_numbers'))
            self.assertFalse(other.cfg.get('mask_prompt_phrases'))
            self.assertFalse(other.cfg.get('mask_prompt_svd'))
            self.assertFalse(other.cfg.get('presence_skip'))
        X, Z = features.transform(stripped.drop(columns='id'))
        self.assertTrue(issparse(X[2]))
        self.assertIn('가나다', features.compact.vec.vocabulary_)
        self.assertNotIn('ω', features.compact.vec.vocabulary_)
        np.testing.assert_array_equal(Z[2][:, -2:], 0)
        third = model.compact.predict(X[2], Z[2])
        expected = raw.copy()
        expected[:, 1] = (3 * raw[:, 1] + third[:, 1]) / 4
        np.testing.assert_allclose(model.predict(X, Z), expected, atol=1e-6)
        np.testing.assert_array_equal(triple[TRAITS[0]], pred[TRAITS[0]])
        replay = predict(restored, stripped.iloc[::-1])
        np.testing.assert_allclose(replay[TRAITS].iloc[::-1], triple[TRAITS], atol=1e-6)
