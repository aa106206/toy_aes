"""Numerical and branch-isolation checks for trait-specific dense L2."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from supplement.neural import Network, ordinal_soft_targets


class ContentDenseL2Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(46)
        self.X = csr_matrix(rng.normal(size=(4, 3)))
        self.Z = rng.normal(size=(4, 2))
        raters = rng.integers(1, 6, size=(4, 2, 2))
        self.Y = raters.mean(axis=2)
        self.targets = ordinal_soft_targets(raters)
        self.cfg = dict(hidden=3, loss='mse', l2=.03, lr=.003,
                        independent_hidden=True, ordinal_weight=.2,
                        ordinal_temperature=1., expression_context_gate=True,
                        gate_input_start=1, gate_l2=.01)

    def network(self, **changes):
        net = Network(3, 2, dict(self.cfg, **changes), [3., 3.], dtype=np.float64)
        net.p['ws'][:] = .1
        net.p['wg'][:] = .2
        return net

    def objective(self, net):
        return net.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)

    def test_all_parameter_gradients(self):
        net = self.network(content_dense_l2=.3)
        _, grads = self.objective(net)
        for key, param in net.p.items():
            for ix in np.ndindex(param.shape):
                old = param[ix]
                param[ix] = old + 1e-5
                plus = self.objective(net)[0]
                param[ix] = old - 1e-5
                minus = self.objective(net)[0]
                param[ix] = old
                self.assertAlmostEqual((plus-minus)/2e-5, grads[key][ix],
                                       delta=2e-6, msg=f'{key} {ix}')

    def test_penalty_is_content_dense_only(self):
        base = self.network()
        strong = self.network(content_dense_l2=.3)
        loss0, grad0 = self.objective(base)
        loss1, grad1 = self.objective(strong)
        expected = .5 * .27 * sum(np.sum(base.p[k][..., 1]**2) for k in ('w1', 'w2'))
        self.assertAlmostEqual(loss1-loss0, expected)
        for key in grad0:
            delta = np.zeros_like(grad0[key])
            if key in ('w1', 'w2'):
                delta[..., 1] = .27 * base.p[key][..., 1]
            np.testing.assert_allclose(grad1[key]-grad0[key], delta, atol=1e-15)

    def test_default_equivalence_and_expression_updates(self):
        base = self.network()
        same = self.network(content_dense_l2=.03)
        strong = self.network(content_dense_l2=.3)
        for _ in range(4):
            for net in (base, same, strong):
                _, grads = self.objective(net)
                net.update(grads)
            for key in base.p:
                np.testing.assert_array_equal(base.p[key], same.p[key])
                if key in ('wg', 'bg'):
                    np.testing.assert_array_equal(base.p[key], strong.p[key])
                else:
                    np.testing.assert_array_equal(base.p[key][..., 0], strong.p[key][..., 0])
            np.testing.assert_array_equal(base.predict(self.X, self.Z)[:, 0],
                                          strong.predict(self.X, self.Z)[:, 0])
        self.assertGreater(np.max(np.abs(base.p['w1'][..., 1]-strong.p['w1'][..., 1])), 0.)

    def test_invalid_configuration(self):
        for changes in ({'content_dense_l2': -.1}, {'content_dense_l2': np.nan},
                        {'content_dense_l2': .1, 'independent_hidden': False}):
            with self.assertRaises(ValueError):
                self.network(**changes)
