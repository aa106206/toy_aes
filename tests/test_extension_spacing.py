"""Synthetic checks for the spacing statistic and expression-only skip."""
import pickle
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from extension.features import Features, SpacingFrequency
from extension.neural import Network, ordinal_soft_targets


class SpacingTests(unittest.TestCase):
    def test_distinct_flags_keep_all_boundary_exposures_and_exclude_whole_doc(self):
        rest = ['가 나.다라.마 바'] * 12
        doc = '가나.가나.가 나.다 라.다  라.마바.마바.마바'
        ref = SpacingFrequency().fit(rest)
        full = SpacingFrequency().fit(rest + [doc])
        opts = dict(directional=True, distinct=True)
        self.assertEqual(ref.rates(doc, directional=True), (5 / 8, 2 / 8))
        self.assertEqual(ref.rates(doc, **opts), (2 / 8, 1 / 8))
        self.assertEqual(full.rates(doc, leave_out=True, **opts), ref.rates(doc, **opts))
        self.assertEqual(full.rates(doc, **opts), (0., 0.))
        self.assertEqual(ref.rates('가.나', **opts), (0., 0.))

    def test_distinct_scaling_and_unseen_prompt_replay(self):
        cfg = dict(analyzer='char_wb', ngram_min=1, ngram_max=2, min_df=1,
                   max_features=100, svd=0, surface=False, unusual_spacing=True,
                   directional_spacing=True, distinct_spacing=True, topic_breadth=True,
                   jamo_alternatives=True)
        frame = pd.DataFrame(dict(text=['가 나.다라.마 바.사아'] * 12 + ['가나.가나.다 라'],
                                  prompt=['문항'] * 13))
        f = Features(cfg)
        _, z = f.fit_transform(frame)
        np.testing.assert_allclose(f.scaler.inverse_transform(z)[-1, -5:-3], [1/3, 1/3])
        replay = pickle.loads(pickle.dumps(f))
        val = pd.DataFrame(dict(text=['마바.마바.사 아', '마바.다라'], prompt=['미지'] * 2,
                                id=['a', 'b'], expression_2=[1, 5]))
        _, u = replay.transform(val)
        np.testing.assert_allclose(replay.scaler.inverse_transform(u)[:, -5:-3],
                                   [[1/3, 1/3], [1/2, 0.]], atol=1e-6)
        np.testing.assert_array_equal(u[:, -2:], 0.)
        _, v = f.transform(val[['text', 'prompt']].iloc[::-1])
        np.testing.assert_array_equal(u, v[::-1])

    def test_directional_counts_and_whole_document_exclusion(self):
        rest = ['가 나.다라'] * 12
        doc = '가나.가나.다 라.다라.가 나'
        ref = SpacingFrequency().fit(rest)
        full = SpacingFrequency().fit(rest + [doc])
        rates = full.rates(doc, leave_out=True, directional=True)
        self.assertEqual(rates, (2 / 5, 1 / 5))
        self.assertEqual(rates, ref.rates(doc, directional=True))
        self.assertAlmostEqual(sum(rates), ref.rate(doc))
        self.assertEqual(full.rates(doc, directional=True), (0., 0.))
        self.assertEqual(ref.rates('가.나', directional=True), (0., 0.))

    def test_directional_scaling_and_unseen_prompt_replay(self):
        cfg = dict(analyzer='char', ngram_min=1, ngram_max=2, min_df=1,
                   max_features=100, svd=0, surface=False, unusual_spacing=True,
                   directional_spacing=True, topic_breadth=True)
        train = pd.DataFrame(dict(text=['가 나.다라.마 바'] * 12 + ['가나', '다 라'],
                                  prompt=['문항'] * 14))
        features = Features(cfg)
        _, z = features.fit_transform(train)
        self.assertEqual(features.spacing_width, 2)
        np.testing.assert_allclose(features.scaler.inverse_transform(z)[-2:, -4:-2],
                                   np.eye(2), atol=1e-6)
        restored = pickle.loads(pickle.dumps(features))
        frame = pd.DataFrame(dict(text=['마바', '가나'], prompt=['미지'] * 2,
                                  id=['a', 'b'], expression_2=[1, 5]))
        _, u = restored.transform(frame)
        np.testing.assert_array_equal(u[:, -2:], 0)
        np.testing.assert_allclose(restored.scaler.inverse_transform(u)[:, -4:-2],
                                   [[1, 0], [0, 0]], atol=1e-6)
        _, v = restored.transform(frame[['text', 'prompt']].iloc[::-1])
        np.testing.assert_array_equal(u, v[::-1])

    def test_directional_gradient_and_topic_isolation(self):
        rng = np.random.default_rng(32)
        x = csr_matrix(rng.normal(size=(7, 3)))
        z = rng.normal(size=(7, 8))
        raters = rng.integers(1, 6, (7, 2, 2))
        targets = ordinal_soft_targets(raters)
        cfg = dict(hidden=3, loss='mse', l2=.02, lr=.003, independent_hidden=True,
                   ordinal_weight=.2, expression_context_gate=True, gate_input_start=1,
                   content_topics=True, expression_spacing=2)
        net = Network(3, 8, cfg, [3., 3.], dtype=np.float64)
        net.p['w_topics'][:] = [.14, -.07]
        base = net.predict(x, z)
        weights = net.p['w_spacing']
        weights[:] = [-.22, .12]
        diff = net.predict(x, z) - base
        np.testing.assert_allclose(diff[:, 0], z[:, 4:6] @ weights)
        np.testing.assert_array_equal(diff[:, 1], 0.)

        def objective():
            return net.loss_grads(x, z, raters.mean(axis=2), ordinal_targets=targets)

        _, grads = objective()
        for j in range(2):
            old = weights[j]
            weights[j] = old + 1e-5
            plus = objective()[0]
            weights[j] = old - 1e-5
            minus = objective()[0]
            weights[j] = old
            self.assertAlmostEqual(grads['w_spacing'][j], (plus-minus)/2e-5, delta=2e-6)

    def test_overlapping_boundaries_and_support(self):
        ref = SpacingFrequency().fit(['가나', '나 다'] * 12 + ['다라'] * 11)
        self.assertEqual(ref.rate('가  나다 라'), 2 / 3)
        self.assertEqual(ref.rate('가나 다'), 0)
        self.assertEqual(ref.rate('가.나!다 7 라'), 0)
        self.assertEqual(ref.rate('마바사'), 0)
        # At exactly .95 the smoothed opposite probability is insufficient.
        threshold = SpacingFrequency().fit(['가나'] * 28 + ['가 나'])
        self.assertEqual(threshold.rate('가 나'), 0)

    def test_leave_out_all_occurrences_of_both_forms(self):
        doc = '가 나.가 나.가나.'
        for support in (11, 12):
            rest = ['가나'] * support
            full = SpacingFrequency().fit(rest + [doc])
            reference = SpacingFrequency().fit(rest)
            rate = full.rate(doc, leave_out=True)
            self.assertEqual(rate, reference.rate(doc))
            self.assertEqual(rate, 2 / 3 if support == 12 else 0)
            self.assertEqual(full.rate(doc), 0)

    def test_fit_and_reuse_with_unseen_prompt_and_no_metadata(self):
        cfg = dict(analyzer='char_wb', ngram_min=1, ngram_max=2, min_df=1,
                   max_features=100, svd=0, surface=False, unusual_spacing=True)
        train = pd.DataFrame({'text': ['가나'] * 12 + ['가 나']})
        features = Features(cfg)
        _, z = features.fit_transform(train)
        rates = features.scaler.inverse_transform(z)[:, -1]
        np.testing.assert_allclose(rates, [0] * 12 + [1], atol=1e-6)
        restored = pickle.loads(pickle.dumps(features))
        inference = pd.DataFrame({'text': ['가 나', '나 다'], 'prompt': ['새 문항'] * 2,
                                  'expression_2': [1, 5], 'id': ['a', 'b']})
        _, u = restored.transform(inference)
        np.testing.assert_allclose(restored.scaler.inverse_transform(u)[:, -1], 0, atol=1e-6)
        _, v = restored.transform(inference[['text']].iloc[::-1])
        np.testing.assert_array_equal(u, v[::-1])
        self.assertEqual(features.spacing.totals, restored.spacing.totals)

    def test_gradient_initialization_and_content_isolation(self):
        rng = np.random.default_rng(4)
        x = csr_matrix(rng.normal(size=(5, 3)))
        z = rng.normal(size=(5, 4))
        raters = rng.integers(1, 6, (5, 2, 2))
        targets = ordinal_soft_targets(raters)
        cfg = dict(hidden=3, loss='mse', l2=.02, lr=.003, independent_hidden=True,
                   ordinal_weight=.2, expression_context_gate=True, gate_input_start=1)
        base = Network(3, 3, cfg, [3., 3.], dtype=np.float64)
        net = Network(3, 4, dict(cfg, expression_spacing=True), [3., 3.], dtype=np.float64)
        for key in ('ws', 'wg'):
            base.p[key][:] = net.p[key][:] = .15
        np.testing.assert_array_equal(base.predict(x, z[:, :-1]), net.predict(x, z))
        net.p['w_spacing'][:] = -.15

        def objective(model, inputs):
            return model.loss_grads(x, inputs, raters.mean(axis=2), ordinal_targets=targets)

        _, grads = objective(net, z)
        for key, param in net.p.items():
            for idx in np.ndindex(param.shape):
                old = param[idx]
                param[idx] = old + 1e-5
                plus = objective(net, z)[0]
                param[idx] = old - 1e-5
                minus = objective(net, z)[0]
                param[idx] = old
                self.assertAlmostEqual(grads[key][idx], (plus-minus)/2e-5, delta=2e-6, msg=key)
        for _ in range(3):
            for model, inputs in ((base, z[:, :-1]), (net, z)):
                model.update(objective(model, inputs)[1])
            diff = net.predict(x, z) - base.predict(x, z[:, :-1])
            np.testing.assert_array_equal(diff[:, 1], 0)
            self.assertGreater(np.max(np.abs(diff[:, 0])), 0)
