"""Finite differences and identity/stability checks for contextual lexical gating."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from supplement.neural import Network, ordinal_soft_targets


class ContextGateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(94)
        self.X = csr_matrix(self.rng.normal(size=(4, 3)))
        self.Z = self.rng.normal(size=(4, 2))
        raters = self.rng.integers(1, 6, size=(4, 2, 2))
        self.Y = raters.mean(axis=2)
        self.targets = ordinal_soft_targets(raters)
        self.cfg = dict(hidden=3, loss='mse', l2=.03, lr=.003,
                        ordinal_weight=.2, ordinal_temperature=1., expression_context_gate=True)

    def test_parameter_gradients(self):
        for independent in (False, True):
            for skip in (False, True):
                cfg = dict(self.cfg, independent_hidden=independent, sparse_skip=skip, gate_l2=.17)
                net = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
                for key in ('ws', 'wg', 'bg'):
                    net.p[key][:] = self.rng.normal(size=net.p[key].shape) * .2
                def objective():
                    return net.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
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
                                               delta=2e-6, msg=f'{independent} {skip} {key}')

    def test_identity_gate_preserves_predictions_and_rng(self):
        base = Network(3, 2, dict(self.cfg, expression_context_gate=False), [3., 3.])
        gated = Network(3, 2, self.cfg, [3., 3.])
        base.p['ws'][:] = gated.p['ws'][:] = .3
        np.testing.assert_array_equal(base.predict(self.X, self.Z), gated.predict(self.X, self.Z))
        np.testing.assert_array_equal(base.rng.random(5), gated.rng.random(5))

    def test_saturated_gate_is_finite(self):
        net = Network(3, 2, self.cfg, [3., 3.], dtype=np.float64)
        net.p['ws'][:] = .3
        net.p['bg'][:] = [-1000.]
        loss, grads = net.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
        self.assertTrue(np.isfinite(loss))
        for grad in grads.values():
            self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_array_equal(grads['bg'], [0.])

    def test_content_training_unchanged(self):
        cfg = dict(self.cfg, independent_hidden=True)
        base = Network(3, 2, dict(cfg, expression_context_gate=False), [3., 3.], dtype=np.float64)
        gated = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
        for _ in range(4):
            for net in (base, gated):
                _, grads = net.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
                net.update(grads)
            np.testing.assert_array_equal(base.predict(self.X, self.Z)[:, 1], gated.predict(self.X, self.Z)[:, 1])
        self.assertGreater(np.max(np.abs(base.predict(self.X, self.Z)[:, 0] - gated.predict(self.X, self.Z)[:, 0])), 0)

    def test_gate_penalty_changes_only_gate_gradient(self):
        base = Network(3, 2, self.cfg, [3., 3.], dtype=np.float64)
        strong = Network(3, 2, dict(self.cfg, gate_l2=.17), [3., 3.], dtype=np.float64)
        for net in (base, strong):
            net.p['wg'][:] = .4
            net.p['bg'][:] = .2
            net.p['ws'][:] = .3
        loss0, grad0 = base.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
        loss1, grad1 = strong.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
        np.testing.assert_array_equal(base.predict(self.X, self.Z), strong.predict(self.X, self.Z))
        self.assertAlmostEqual(loss1-loss0, .5*(.17-.03)*np.sum(base.p['wg']**2))
        for key in grad0:
            if key == 'wg':
                np.testing.assert_allclose(grad1[key]-grad0[key], (.17-.03)*base.p[key])
            else:
                np.testing.assert_array_equal(grad0[key], grad1[key])

    def test_selected_gate_input_gradients(self):
        cfg = dict(self.cfg, independent_hidden=True, gate_input_start=1, gate_l2=.01)
        net = Network(3, 2, cfg, [3., 3.], dtype=np.float64)
        for key in ('ws', 'wg', 'bg'):
            net.p[key][:] = self.rng.normal(size=net.p[key].shape) * .2
        self.assertEqual(net.p['wg'].shape, (1, 1))
        def objective():
            return net.loss_grads(self.X, self.Z, self.Y, ordinal_targets=self.targets)
        _, grads = objective()
        for key, param in net.p.items():
            for index in np.ndindex(param.shape):
                old = param[index]
                param[index] = old + 1e-5
                plus = objective()[0]
                param[index] = old - 1e-5
                minus = objective()[0]
                param[index] = old
                self.assertAlmostEqual((plus-minus)/2e-5, grads[key][index], delta=2e-6, msg=key)

    def test_gate_excludes_prefix_and_uses_suffix(self):
        net = Network(3, 2, dict(self.cfg, gate_input_start=1), [3., 3.], dtype=np.float64)
        net.p['w2'][:] = 0  # Isolate the gate's dependence on dense inputs.
        net.p['wg'][:] = .4
        net.p['ws'][:] = .3
        original = net.predict(self.X, self.Z)
        changed = self.Z.copy()
        changed[:, 0] += 5
        np.testing.assert_array_equal(original, net.predict(self.X, changed))
        changed[:, 1] += 5
        shifted = net.predict(self.X, changed)
        self.assertGreater(np.max(np.abs(original[:, 0]-shifted[:, 0])), 0)
        np.testing.assert_array_equal(original[:, 1], shifted[:, 1])

    def test_invalid_gate_slice_rejected(self):
        for start in (-1, 2, 1.5):
            with self.assertRaises(ValueError):
                Network(3, 2, dict(self.cfg, gate_input_start=start), [3., 3.])
