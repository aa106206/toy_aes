"""Synthetic checks for prompt-conditioned vocabulary and content weights."""
import pickle
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from extension.features import Features, TopicBreadth, shared_numbers
from extension.neural import Network, ordinal_soft_targets


class TopicTests(unittest.TestCase):
    def test_prompt_numbers_use_whole_distinct_runs_on_original_text(self):
        self.assertEqual(shared_numbers('12개 12 3 4 05', '12 34 5'), 1)
        self.assertEqual(shared_numbers('3.14와 3', '14 3'), 2)
        self.assertEqual(shared_numbers('11', '1'), 0)
        self.assertEqual(shared_numbers('가', '나'), 0)

    def test_number_coverage_replays_on_unseen_prompts_without_metadata(self):
        cfg = dict(analyzer='char', compact_text=True, ngram_min=1, ngram_max=3,
                   min_df=1, max_features=100, svd=0, surface=False,
                   topic_breadth=True, prompt_numbers=True)
        train = pd.DataFrame(dict(text=['가 1 2', '나 2', '다 3'], prompt=['1 2'] * 3))
        f = Features(cfg)
        _, z = f.fit_transform(train)
        np.testing.assert_allclose(f.scaler.inverse_transform(z)[:, -3], [2, 1, 0], atol=1e-6)
        restored = pickle.loads(pickle.dumps(f))
        np.testing.assert_array_equal(restored.transform(train)[1][:, -3], z[:, -3])
        val = pd.DataFrame(dict(text=['7 8', '7 8'], prompt=['7 8', '78'],
                                id=['a', 'b'], content_2=[1, 5], prompt_id=['x', 'x']))
        _, u = restored.transform(val)
        np.testing.assert_array_equal(u[:, -2:], 0)
        np.testing.assert_array_equal(u[:, -3], z[[0, 2], -3])
        plain = val[['text', 'prompt']]
        np.testing.assert_array_equal(restored.transform(plain.iloc[::-1])[1], u[::-1])
        np.testing.assert_array_equal(restored.transform(plain.iloc[:1])[1], u[:1])
        np.testing.assert_array_equal(restored.scaler.mean_, f.scaler.mean_)

    def test_copy_exclusion_and_distinct_detached_pairs(self):
        ref = TopicBreadth().fit(['사과'] * 5 + ['과일'] * 5,
                                 ['가나 사과'] * 5 + ['사과'] * 5)
        # 다라 appears in both contexts, 마바 only outside. 사과 is copied.
        result = ref.values('사과', '가나 다라!다라 마바. 사과 마바')
        np.testing.assert_allclose(result, np.array([1, 1]) / np.sqrt(3))
        self.assertEqual(ref.values('사과', '사과. 123'), (0., 0.))

    def test_leave_out_matches_refit_at_support_and_rate_thresholds(self):
        doc = '가나 가나.다라'
        for support in (4, 5):
            # With five hits among six local documents and one among six
            # outside, the held-out rate ratio equals five exactly.
            prompts = ['가'] * 6 + ['나'] * 6
            texts = ['가나'] * support + ['무관'] * (6 - support) + ['가나'] + ['기타'] * 5
            ref = TopicBreadth().fit(prompts, texts)
            full = TopicBreadth().fit(prompts + ['가'], texts + [doc])
            actual = full.values('가', doc, leave_out=True)
            np.testing.assert_allclose(actual, ref.values('가', doc))
            self.assertAlmostEqual(actual[0], (support == 5) / np.sqrt(2))
            self.assertEqual(full.prompt_df['가']['가나'], support + 1)

    def test_neutral_unseen_and_no_metadata_or_batch_dependency(self):
        cfg = dict(analyzer='char', ngram_min=1, ngram_max=2, min_df=1,
                   max_features=100, svd=0, surface=False, topic_breadth=True)
        train = pd.DataFrame(dict(text=['가나'] * 5 + ['마바'] * 6,
                                  prompt=['갑'] * 5 + ['을'] * 6))
        features = Features(cfg)
        _, z = features.fit_transform(train)
        # Only four other local examples for the first group while training.
        np.testing.assert_allclose(features.scaler.inverse_transform(z)[:5, -2:], [[0., 1.]] * 5)
        restored = pickle.loads(pickle.dumps(features))
        val = pd.DataFrame(dict(text=['가나', '마바'], prompt=['갑', '병'],
                                id=['x', 'y'], prompt_id=['foo', 'foo'], content_2=[1, 5]))
        _, u = restored.transform(val)
        np.testing.assert_array_equal(u[1, -2:], 0)
        np.testing.assert_allclose(restored.scaler.inverse_transform(u)[0, -2:], [1., 0.], atol=1e-6)
        _, v = restored.transform(val[['prompt', 'text']].iloc[::-1])
        np.testing.assert_array_equal(u, v[::-1])
        np.testing.assert_array_equal(restored.transform(val.iloc[:1])[1], u[:1])
        self.assertEqual(features.topics.prompt_df, restored.topics.prompt_df)

    def test_gradients_and_expression_isolation(self):
        for numbers in (False, True):
            with self.subTest(prompt_numbers=numbers):
                self.check_private_gradients(numbers)

    def check_private_gradients(self, numbers):
        rng = np.random.default_rng(27)
        x = csr_matrix(rng.normal(size=(6, 3)))
        z = rng.normal(size=(6, 6 + int(numbers)))
        raters = rng.integers(1, 6, (6, 2, 2))
        targets = ordinal_soft_targets(raters)
        cfg = dict(hidden=3, loss='mse', l2=.015, lr=.003, independent_hidden=True,
                   expression_spacing=True, ordinal_weight=.2, content_dense_l2=.001,
                   expression_context_gate=True, gate_input_start=1)
        base = Network(3, 4, cfg, [3., 3.], dtype=np.float64)
        net = Network(3, z.shape[1], dict(cfg, content_topics=True, prompt_numbers=numbers),
                      [3., 3.], dtype=np.float64)
        for model in (base, net):
            model.p['ws'][:] = .15
            model.p['w_spacing'][:] = -.1
        np.testing.assert_array_equal(base.predict(x, z[:, :4]), net.predict(x, z))
        net.p['w_topics'][:] = ([.1] if numbers else []) + [.2, -.3]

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
            for model, inputs in ((base, z[:, :4]), (net, z)):
                model.update(objective(model, inputs)[1])
            diff = net.predict(x, z) - base.predict(x, z[:, :4])
            np.testing.assert_array_equal(diff[:, 0], 0)
            self.assertGreater(np.max(np.abs(diff[:, 1])), 0)
