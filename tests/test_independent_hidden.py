"""Numerical and isolation checks for the untied trait representation."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from src.neural import Network


class IndependentHiddenTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.X = csr_matrix(rng.normal(size=(4, 3)))
        self.Z = rng.normal(size=(4, 2))
        self.Y = rng.normal(size=(4, 2)) + 3
        self.cfg = dict(hidden=3, loss='mse', huber_delta=.8, l2=.03,
                        lr=.001, sparse_skip=True, independent_hidden=True)

    def network(self, **changes):
        return Network(3, 2, {**self.cfg, **changes}, [3., 3.], dtype=np.float64)

    def test_independent_numerical_gradients(self):
        for loss in ('mse', 'huber'):
            for skip in (False, True):
                net = self.network(loss=loss, sparse_skip=skip)
                # Nonzero sparse weights exercise both skip and regularization.
                net.p['ws'][:] = .07
                _, grads = net.loss_grads(self.X, self.Z, self.Y)
                for key, param in net.p.items():
                    for ix in np.ndindex(param.shape):
                        old = param[ix]
                        param[ix] = old + 1e-5
                        plus = net.loss_grads(self.X, self.Z, self.Y)[0]
                        param[ix] = old - 1e-5
                        minus = net.loss_grads(self.X, self.Z, self.Y)[0]
                        param[ix] = old
                        self.assertAlmostEqual((plus-minus)/2e-5, grads[key][ix],
                                               delta=2e-6, msg=f'{loss} {skip} {key} {ix}')

    def test_initial_predictions_match_shared(self):
        shared = self.network(independent_hidden=False)
        independent = self.network()
        np.testing.assert_allclose(shared.predict(self.X, self.Z),
                                   independent.predict(self.X, self.Z), atol=1e-14)
        for j in range(2):
            np.testing.assert_array_equal(independent.p['w1'][:, :, j], shared.p['w1'])
        np.testing.assert_array_equal(independent.rng.random(5), shared.rng.random(5))

    def test_other_trait_targets_cannot_change_branch_update(self):
        for changed_trait in range(2):
            original = self.network()
            changed = self.network()
            targets = self.Y.copy()
            targets[:, changed_trait] += 1.5
            _, grad_original = original.loss_grads(self.X, self.Z, self.Y)
            _, grad_changed = changed.loss_grads(self.X, self.Z, targets)
            original.update(grad_original)
            changed.update(grad_changed)
            unaffected = 1 - changed_trait
            for key in original.p:
                np.testing.assert_array_equal(original.p[key][..., unaffected],
                                              changed.p[key][..., unaffected])
            np.testing.assert_array_equal(original.predict(self.X, self.Z)[:, unaffected],
                                          changed.predict(self.X, self.Z)[:, unaffected])
            self.assertGreater(np.max(np.abs(original.p['w1'][..., changed_trait]
                                            - changed.p['w1'][..., changed_trait])), 0.)


if __name__ == '__main__':
    unittest.main()
