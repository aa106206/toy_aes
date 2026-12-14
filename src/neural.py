"""Explicit NumPy forward/backward and Adam, with a sparse linear skip branch.

SciPy sparse matrices only store/multiply text features. No autodiff or neural
framework is used. Output = mean + X Ws + relu(Z W1 + b1) W2 + b2.
With independent_hidden, W1 and b1 have a final trait axis and each output
uses only its own hidden activations. Both branches start from the shared draw.
"""
import numpy as np


class Network:
    def __init__(self, n_sparse, n_dense, cfg, mean, seed=17, dtype=np.float32):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        h = cfg['hidden']
        self.p = {
            'w1': (self.rng.normal(size=(n_dense, h)) * np.sqrt(2 / n_dense)).astype(dtype),
            'b1': np.zeros(h, dtype=dtype),
            'w2': (self.rng.normal(size=(h, 2)) * 0.01).astype(dtype),
            'b2': np.asarray(mean, dtype=dtype).copy(),
            'ws': np.zeros((n_sparse, 2), dtype=dtype),
        }
        if cfg.get('independent_hidden', False):
            # Clone after all random draws to preserve the shared model's
            # initial predictions and RNG state, then train the copies freely.
            for k in ('w1', 'b1'):
                self.p[k] = np.repeat(self.p[k][..., None], 2, axis=-1)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    def forward(self, X, Z, training=False):
        independent = self.cfg.get('independent_hidden', False)
        if independent:
            a = np.stack([Z @ self.p['w1'][:, :, j] for j in range(2)], axis=-1) + self.p['b1']
        else:
            a = Z @ self.p['w1'] + self.p['b1']
        h = np.maximum(a, 0)
        mask = None
        if training and self.cfg.get('dropout', 0):
            keep = 1 - self.cfg['dropout']
            mask = (self.rng.random(h.shape) < keep) / keep
            h = h * mask
        y = (np.sum(h * self.p['w2'], axis=1) if independent else h @ self.p['w2']) + self.p['b2']
        if self.cfg.get('sparse_skip', True):
            y = y + X @ self.p['ws']
        return y, (a, h, mask)

    def loss_grads(self, X, Z, Y, training=False):
        y, (a, h, mask) = self.forward(X, Z, training)
        e = y - Y
        if self.cfg['loss'] == 'huber':
            d = self.cfg.get('huber_delta', 1.)
            ae = np.abs(e)
            loss = np.mean(np.where(ae <= d, .5 * e**2, d * (ae - .5*d)))
            dy = np.clip(e, -d, d) / e.size
        else:
            loss = np.mean(e**2)
            dy = 2 * e / e.size
        independent = self.cfg.get('independent_hidden', False)
        dh = dy[:, None, :] * self.p['w2'] if independent else dy @ self.p['w2'].T
        if mask is not None:
            dh = dh * mask
        da = dh * (a > 0)
        g = {'w2': np.sum(h * dy[:, None, :], axis=0) if independent else h.T @ dy,
             'b2': dy.sum(axis=0),
             'w1': np.stack([Z.T @ da[:, :, j] for j in range(2)], axis=-1) if independent else Z.T @ da,
             'b1': da.sum(axis=0),
             'ws': np.asarray(X.T @ dy) if self.cfg.get('sparse_skip', True) else np.zeros_like(self.p['ws'])}
        for k in ('w1', 'w2', 'ws'):
            loss += .5 * self.cfg['l2'] * np.sum(self.p[k]**2)
            g[k] += self.cfg['l2'] * self.p[k]
        return float(loss), g

    def update(self, grads):
        self.step += 1
        for k, grad in grads.items():
            self.m[k] = .9 * self.m[k] + .1 * grad
            self.v[k] = .999 * self.v[k] + .001 * grad**2
            mh = self.m[k] / (1 - .9**self.step)
            vh = self.v[k] / (1 - .999**self.step)
            self.p[k] -= self.cfg['lr'] * mh / (np.sqrt(vh) + 1e-8)

    def predict(self, X, Z):
        return self.forward(X, Z)[0]
