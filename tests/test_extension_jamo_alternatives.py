"""Synthetic checks for the private word-padded spelling statistic."""
import pickle
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from extension.features import Features, JamoAlternatives
from extension.neural import Network


class JamoTests(unittest.TestCase):
    def test_one_component_and_exact_neighbors(self):
        ref = JamoAlternatives().fit(['마가다'] * 12)
        for variant in ('마나다', '마거다', '마각다'):
            self.assertEqual(ref.rate(variant), 1/3)
        for other in ('마가다', '마너다', '마각 라', '나각다', '마 각다', '123'):
            self.assertEqual(ref.rate(other), 0.)
        self.assertEqual(JamoAlternatives().fit(['가'] * 12).rate('각.각'), 1.)

    def test_support_ratio_and_document_removal(self):
        for same, alt, expected in ((0, 11, 0), (0, 12, 1), (1, 19, 0),
                                    (1, 20, 1), (2, 40, 1), (3, 100, 0)):
            other = ['각'] * same + ['가'] * alt
            doc = '각 각 각 가 가'
            ref = JamoAlternatives().fit(other)
            full = JamoAlternatives().fit(other + [doc])
            self.assertEqual(ref.rate(doc), 3 * expected / 5)
            self.assertEqual(full.rate(doc, leave_out=True), ref.rate(doc))

    def test_train_scaling_and_unseen_prompt_replay(self):
        frame = pd.DataFrame(dict(text=['가 나다'] * 12 + ['각 나다'], prompt=['한'] * 13))
        f = Features(dict(analyzer='char_wb', ngram_min=1, ngram_max=2, min_df=1,
                          max_features=100, svd=0, surface=False, unusual_spacing=True,
                          directional_spacing=True, topic_breadth=True, jamo_alternatives=True))
        _, z = f.fit_transform(frame)
        self.assertEqual(f.spacing_width, 3)
        self.assertAlmostEqual(f.scaler.inverse_transform(z)[-1, -3], 1/3)
        replay = pickle.loads(pickle.dumps(f))
        val = pd.DataFrame(dict(text=['간 나다', '가 나다'], prompt=['새'] * 2,
                                id=['a', 'b'], expression_2=[1, 5]))
        _, u = replay.transform(val)
        np.testing.assert_array_equal(u[:, -2:], 0)
        np.testing.assert_allclose(f.scaler.inverse_transform(u)[:, -3], [1/3, 0], atol=1e-6)
        _, v = f.transform(val[['text', 'prompt']].iloc[::-1])
        np.testing.assert_array_equal(u, v[::-1])

    def test_third_expression_weight_gradient_and_content_isolation(self):
        rng = np.random.default_rng(17)
        x = csr_matrix(rng.normal(size=(5, 4)))
        z = rng.normal(size=(5, 8))
        y = rng.normal(size=(5, 2))
        cfg = dict(hidden=3, expression_spacing=3, content_topics=True,
                   independent_hidden=True, loss='mse', l2=.01)
        model = Network(4, 8, cfg, [3., 3.], dtype=np.float64)
        base = model.predict(x, z)
        w = model.p['w_spacing']
        w[2] = -.12
        delta = model.predict(x, z) - base
        np.testing.assert_allclose(delta[:, 0], w[2] * z[:, -3])
        np.testing.assert_array_equal(delta[:, 1], 0.)
        grad = model.loss_grads(x, z, y)[1]['w_spacing'][2]
        w[2] += 1e-5
        plus = model.loss_grads(x, z, y)[0]
        w[2] -= 2e-5
        minus = model.loss_grads(x, z, y)[0]
        self.assertAlmostEqual(grad, (plus - minus) / 2e-5, places=7)
