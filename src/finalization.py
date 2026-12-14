"""Bounded finalization controls; original inference/training sources stay intact.

The masked-feature trainer deliberately mirrors src.train.fit. Setting standardized
columns to zero preserves dimensions and random initialization for feature controls.
"""
import copy
import numpy as np
from src.neural import Network
from src.train import feature_data, mean_qwk, prediction_frame, calibrate
from evaluate import TRAITS, score


class MaskedFeatures:
    def __init__(self, base, columns):
        self.base = base
        self.columns = list(columns)

    def transform(self, frame):
        X, Z = self.base.transform(frame)
        Z[:, self.columns] = 0
        return X, Z


def fit_control(train, val, cfg, columns=()):
    extractor, X, Z, V, U = feature_data(train, val, cfg['features'])
    Z, U = Z.copy(), U.copy()
    if columns:
        Z[:, list(columns)] = 0
        U[:, list(columns)] = 0
        extractor = MaskedFeatures(extractor, columns)
    Y = train[TRAITS].to_numpy(np.float32)
    model = Network(X.shape[1], Z.shape[1], cfg['model'], Y.mean(axis=0), cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    best, stale, best_params, curve = -np.inf, 0, None, []
    batch = cfg['model']['batch_size']
    for epoch in range(cfg['model']['epochs']):
        ix = rng.permutation(len(train))
        losses = []
        for pos in range(0, len(ix), batch):
            ind = ix[pos:pos+batch]
            loss, grad = model.loss_grads(X[ind], Z[ind], Y[ind], training=True)
            if not np.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            model.update(grad)
            losses.append(loss)
        p = model.predict(V, U)
        val_qwk = mean_qwk(val, p)
        curve.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)),
                      'val_qwk': val_qwk,
                      'val_mse': float(np.mean((np.clip(p, 1, 5)-val[TRAITS].to_numpy())**2))})
        if val_qwk > best:
            best, best_params, stale = val_qwk, copy.deepcopy(model.p), 0
        else:
            stale += 1
        if stale >= cfg['model']['patience']:
            break
    model.p = best_params
    p = model.predict(V, U)
    calibration = [(1., 0.), (1., 0.)]
    if cfg.get('calibration'):
        for j, t in enumerate(TRAITS):
            best_metric = -np.inf
            for scale in (.8, 1., 1.2, 1.4, 1.6):
                for shift in (-.2, -.1, 0., .1, .2):
                    pred = prediction_frame(val, p.copy())
                    pred[t] = (p[:, j]-3)*scale+3+shift
                    metric = score(val, pred)[t]['qwk']
                    if metric > best_metric:
                        best_metric, calibration[j] = metric, (scale, shift)
        p = calibrate(p, calibration)
    return prediction_frame(val, p), {
        'model': model, 'features': extractor, 'config': cfg,
        'calibration': calibration, 'curve': curve, 'masked_columns': list(columns)}


def fast_qwk(a, b):
    """Quadratic kappa via moments; verified against official sklearn evaluator."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    observed = np.mean((a-b)**2)
    expected = np.mean(a*a)+np.mean(b*b)-2*np.mean(a)*np.mean(b)
    return 1-observed/expected if expected > 0 else np.nan


def remove_overlap(train, validation):
    keep = ~train.text.isin(set(validation.text))
    return train.loc[keep].reset_index(drop=True), int((~keep).sum())
