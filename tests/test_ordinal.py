"""Finite differences, numerical stability and rater semantics for ordinal BCE."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from supplement.neural import Network, ordinal_loss_grad, ordinal_soft_targets


class OrdinalTests(unittest.TestCase):
    def test_rater_targets(self):
        targets = ordinal_soft_targets(np.array([[[1, 5], [3, 3]]]))
        np.testing.assert_array_equal(targets, [[[.5, .5, .5, .5], [1, 1, 0, 0]]])

    def test_extreme_logits_and_direction(self):
        y = np.array([[-1000., 1000.]])
        loss, grad = ordinal_loss_grad(y, np.array([[[1.]*4, [0.]*4]]), .5)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.isfinite(grad).all())
        self.assertLess(grad[0, 0], 0)
        self.assertGreater(grad[0, 1], 0)

    def test_all_network_parameters_finite_difference(self):
        rng = np.random.default_rng(41)
        X = csr_matrix(rng.normal(size=(4, 3)))
        Z = rng.normal(size=(4, 2))
        raters = rng.integers(1, 6, size=(4, 2, 2))
        Y = raters.mean(axis=2)
        targets = ordinal_soft_targets(raters)
        for independent in (False, True):
            cfg = dict(hidden=3, loss='mse', l2=.03, lr=.003,
                       independent_hidden=independent, ordinal_weight=.2,
                       ordinal_temperature=.5)
            net = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
            net.p['ws'][:] = .07
            def objective():
                return net.loss_grads(X, Z, Y, ordinal_targets=targets)
            _, grads = objective()
            for key, param in net.p.items():
                for index in np.ndindex(param.shape):
                    old = param[index]
                    param[index] = old + 1e-5
                    plus = objective()[0]
                    param[index] = old - 1e-5
                    minus = objective()[0]
                    param[index] = old
                    self.assertAlmostEqual((plus-minus)/2e-5, grads[key][index],
                                           delta=2e-6, msg=f'{independent} {key} {index}')

    def test_missing_labels_fail_explicitly(self):
        cfg = dict(hidden=2, loss='mse', l2=0., lr=.003, ordinal_weight=.2)
        net = Network(1, 1, cfg, [3., 3.])
        with self.assertRaises(ValueError):
            net.loss_grads(csr_matrix([[1.]]), np.ones((1, 1)), np.ones((1, 2)))
