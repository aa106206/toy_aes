import unittest
import numpy as np
from scipy.sparse import csr_matrix
from src.neural import Network


class NeuralTests(unittest.TestCase):
    def test_numerical_gradients_mse_and_huber(self):
        rng = np.random.default_rng(4)
        X = csr_matrix(rng.normal(size=(4, 3)))
        Z = rng.normal(size=(4, 2))
        Y = rng.normal(size=(4, 2)) + 3
        for loss in ('mse', 'huber'):
            cfg = {'hidden': 3, 'loss': loss, 'huber_delta': .8, 'l2': .03, 'lr': .001, 'sparse_skip': True}
            net = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
            _, grads = net.loss_grads(X, Z, Y)
            for key, param in net.p.items():
                for ix in np.ndindex(param.shape):
                    old = param[ix]
                    param[ix] = old + 1e-5
                    plus = net.loss_grads(X, Z, Y)[0]
                    param[ix] = old - 1e-5
                    minus = net.loss_grads(X, Z, Y)[0]
                    param[ix] = old
                    numerical = (plus-minus)/2e-5
                    self.assertAlmostEqual(numerical, grads[key][ix], delta=2e-6,
                                           msg=f'{loss} {key} {ix}')

    def test_adam_learns_synthetic_mapping(self):
        rng = np.random.default_rng(7)
        X = csr_matrix(rng.normal(size=(40, 3)))
        Z = rng.normal(size=(40, 2))
        Y = 3 + X.toarray() @ rng.normal(size=(3, 2))*.2
        cfg = {'hidden': 4, 'loss': 'mse', 'l2': 0., 'lr': .02, 'sparse_skip': True}
        net = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
        before, _ = net.loss_grads(X,Z,Y)
        for _ in range(200):
            _, g = net.loss_grads(X,Z,Y)
            net.update(g)
        after, _ = net.loss_grads(X,Z,Y)
        self.assertLess(after, before*.01)


if __name__ == '__main__':
    unittest.main()
