"""Explicit NumPy forward/backward and Adam, with a sparse linear skip branch.

SciPy sparse matrices only store/multiply text features. No autodiff or neural
framework is used. Output = mean + X Ws + relu(Z W1 + b1) W2 + b2.
With independent_hidden, W1 and b1 have a final trait axis and each output
uses only its own hidden activations. Optional expression_context_gate modulates
only the first trait sparse skip by 2*sigmoid(Z_gate wg + bg).
Z_gate optionally selects a dense feature suffix using gate_input_start. Both branches start from the shared draw.
"""
import numpy as np


def ordinal_soft_targets(raters):
    """N x traits x raters labels -> cumulative probabilities at four cutpoints."""
    return (np.asarray(raters)[..., None] > np.arange(1.5, 5., 1.)).mean(axis=2)


def ordinal_loss_grad(y, targets, temperature):
    """Stable cumulative BCE and its handwritten derivative in raw score units."""
    if temperature <= 0 or targets.shape != y.shape + (4,):
        raise ValueError('Invalid ordinal temperature or target shape')
    logits = (y[..., None] - np.arange(1.5, 5., 1.)) / temperature
    loss = np.mean(np.logaddexp(0., logits) - targets * logits)
    probability = np.exp(-np.logaddexp(0., -logits))
    grad = (probability - targets).sum(axis=-1) / (targets.size * temperature)
    return float(loss), grad


class Network:
    def __init__(self, n_sparse, n_dense, cfg, mean, seed=17, dtype=np.float32):
        self.cfg = cfg
        if 'content_dense_l2' in cfg:
            if not cfg.get('independent_hidden', False):
                raise ValueError('content_dense_l2 requires independent hidden branches')
            if not np.isfinite(cfg['content_dense_l2']) or cfg['content_dense_l2'] < 0:
                raise ValueError('content_dense_l2 must be finite and nonnegative')
        self.rng = np.random.default_rng(seed)
        h = cfg['hidden']
        # Reserve private columns outside the existing hidden layer and gate.
        n_spacing = int(cfg.get('expression_spacing', False))
        n_dense -= n_spacing
        n_topics = 2 if cfg.get('content_topics') else 0
        n_topics += int(cfg.get('prompt_numbers', False))
        n_dense -= n_topics
        if n_dense < 1:
            raise ValueError('Private features require a separate base dense input')
        self.p = {
            'w1': (self.rng.normal(size=(n_dense, h)) * np.sqrt(2 / n_dense)).astype(dtype),
            'b1': np.zeros(h, dtype=dtype),
            'w2': (self.rng.normal(size=(h, 2)) * 0.01).astype(dtype),
            'b2': np.asarray(mean, dtype=dtype).copy(),
            'ws': np.zeros((n_sparse, 2), dtype=dtype),
        }
        if n_spacing:
            self.p['w_spacing'] = np.zeros(n_spacing, dtype=dtype)
        if n_topics:
            self.p['w_topics'] = np.zeros(n_topics, dtype=dtype)
        if cfg.get('independent_hidden', False):
            # Clone after all random draws to preserve the shared model's
            # initial predictions and RNG state, then train the copies freely.
            for k in ('w1', 'b1'):
                self.p[k] = np.repeat(self.p[k][..., None], 2, axis=-1)
        if cfg.get('expression_context_gate', False):
            start = cfg.get('gate_input_start', 0)
            if not isinstance(start, int) or not 0 <= start < n_dense:
                raise ValueError('gate_input_start must select a nonempty dense suffix')
            self.p['wg'] = np.zeros((n_dense - start, 1), dtype=dtype)
            self.p['bg'] = np.zeros(1, dtype=dtype)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    def _split_dense(self, Z):
        spacing = topics = None
        if 'w_topics' in self.p:
            width = self.p['w_topics'].size
            Z, topics = Z[:, :-width], Z[:, -width:]
        if 'w_spacing' in self.p:
            width = self.p['w_spacing'].size
            Z, spacing = Z[:, :-width], Z[:, -width:]
        return Z, spacing, topics

    def forward(self, X, Z, training=False):
        Z, spacing, topics = self._split_dense(Z)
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
            lexical = X @ self.p['ws']
            if self.cfg.get('expression_context_gate', False):
                probability = np.exp(-np.logaddexp(0., -(Z[:, self.cfg.get('gate_input_start', 0):] @ self.p['wg'] + self.p['bg'])))
                lexical[:, :1] *= 2 * probability
            y = y + lexical
        if 'w_spacing' in self.p:
            y[:, 0] += spacing @ self.p['w_spacing']
        if 'w_topics' in self.p:
            y[:, 1] += topics @ self.p['w_topics']
        return y, (a, h, mask)

    def loss_grads(self, X, Z, Y, training=False, ordinal_targets=None):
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
        weight = self.cfg.get('ordinal_weight', 0.)
        if weight:
            if ordinal_targets is None:
                raise ValueError('Ordinal auxiliary requires training rater labels')
            extra_loss, extra_grad = ordinal_loss_grad(
                y, ordinal_targets, self.cfg.get('ordinal_temperature', .5))
            loss += weight * extra_loss
            dy = dy + weight * extra_grad
        Z, spacing, topics = self._split_dense(Z)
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
        if self.cfg.get('expression_context_gate', False):
            g['wg'] = np.zeros_like(self.p['wg'])
            g['bg'] = np.zeros_like(self.p['bg'])
            if self.cfg.get('sparse_skip', True):
                probability = np.exp(-np.logaddexp(0., -(Z[:, self.cfg.get('gate_input_start', 0):] @ self.p['wg'] + self.p['bg'])))
                dg = dy[:, :1] * (X @ self.p['ws'][:, :1]) * 2 * probability * (1 - probability)
                g['wg'] = Z[:, self.cfg.get('gate_input_start', 0):].T @ dg
                g['bg'] = dg.sum(axis=0)
                sparse_dy = dy.copy()
                sparse_dy[:, :1] *= 2 * probability
                g['ws'] = np.asarray(X.T @ sparse_dy)
        regularized = ('w1', 'w2', 'ws') + (('wg',) if self.cfg.get('expression_context_gate', False) else ())
        if 'w_spacing' in self.p:
            g['w_spacing'] = spacing.T @ dy[:, 0]
            regularized += ('w_spacing',)
        if 'w_topics' in self.p:
            g['w_topics'] = topics.T @ dy[:, 1]
            regularized += ('w_topics',)
        for k in regularized:
            penalty = self.cfg.get('gate_l2', self.cfg['l2']) if k == 'wg' else self.cfg['l2']
            loss += .5 * penalty * np.sum(self.p[k]**2)
            g[k] += penalty * self.p[k]
        if 'content_dense_l2' in self.cfg:
            # Replace only content dense-weight L2; sparse, gate and biases
            # retain their original penalties and parameter initialization.
            extra = self.cfg['content_dense_l2'] - self.cfg['l2']
            for k in ('w1', 'w2'):
                content = self.p[k][..., 1]
                loss += .5 * extra * np.sum(content**2)
                g[k][..., 1] += extra * content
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
