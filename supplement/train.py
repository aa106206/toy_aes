"""Train on train only, select epochs on val; never loads test."""
import copy
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import TRAITS, score
from src.features import Features
from supplement.neural import Network, ordinal_soft_targets


def prediction_frame(frame, values):
    return pd.DataFrame({'id': frame.id.to_numpy(), **{t: values[:, i] for i, t in enumerate(TRAITS)}})


def mean_qwk(frame, values):
    metrics = score(frame, prediction_frame(frame, values))
    return float(np.mean([metrics[t]['qwk'] for t in TRAITS]))


def feature_data(train, val, cfg):
    # Cache is keyed by input text+metadata and feature implementation, never scores.
    cols = ['text', 'prompt', 'keywords']
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    h.update(Path('src/features.py').read_bytes())
    for df in (train, val):
        h.update(df[cols].to_json(force_ascii=False, orient='records').encode())
    path = Path('runs/cache') / (h.hexdigest() + '.pkl')
    if path.exists():
        with path.open('rb') as f:
            return pickle.load(f)
    extractor = Features(cfg)
    X, Z = extractor.fit_transform(train)
    V, U = extractor.transform(val)
    result = extractor, X, Z, V, U
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(result, f, protocol=5)
    return result


def fit(train, val, cfg):
    extractor, X, Z, V, U = feature_data(train, val, cfg['features'])
    Y = train[TRAITS].to_numpy(np.float32)
    ordinal_targets = None
    if cfg['model'].get('ordinal_weight', 0.):
        raters = np.stack([np.asarray(train[t + '_raters'].tolist()) for t in TRAITS], axis=1)
        ordinal_targets = ordinal_soft_targets(raters)
    model = Network(X.shape[1], Z.shape[1], cfg['model'], Y.mean(axis=0), cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    best = -np.inf
    best_params = None
    stale = 0
    curve = []
    batch = cfg['model']['batch_size']
    for epoch in range(cfg['model']['epochs']):
        ix = rng.permutation(len(train))
        losses = []
        for pos in range(0, len(ix), batch):
            ind = ix[pos:pos+batch]
            loss, grad = model.loss_grads(
                X[ind], Z[ind], Y[ind], training=True,
                ordinal_targets=None if ordinal_targets is None else ordinal_targets[ind])
            if not np.isfinite(loss):
                raise ValueError('Non-finite training loss')
            model.update(grad)
            losses.append(loss)
        p = model.predict(V, U)
        val_qwk = mean_qwk(val, p)
        val_mse = float(np.mean((np.clip(p, 1, 5) - val[TRAITS].to_numpy())**2))
        curve.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'val_qwk': val_qwk, 'val_mse': val_mse})
        print(json.dumps(curve[-1]), flush=True)
        if val_qwk > best:
            best = val_qwk
            best_params = copy.deepcopy(model.p)
            stale = 0
        else:
            stale += 1
        if stale >= cfg['model']['patience']:
            break
    model.p = best_params
    p = model.predict(V, U)
    # Optional affine calibration; selected on val only, documented as such.
    calibration = [(1., 0.), (1., 0.)]
    if cfg.get('calibration'):
        for j, t in enumerate(TRAITS):
            best_metric = -np.inf
            for scale in (0.8, 1., 1.2, 1.4, 1.6):
                for shift in (-.2, -.1, 0., .1, .2):
                    pred = prediction_frame(val, p.copy())
                    pred[t] = (p[:, j] - 3) * scale + 3 + shift
                    value = score(val, pred)[t]['qwk']
                    if value > best_metric:
                        best_metric = value
                        calibration[j] = (scale, shift)
        p = calibrate(p, calibration)
    bundle = {'model': model, 'features': extractor, 'calibration': calibration, 'config': cfg, 'curve': curve}
    return prediction_frame(val, p), bundle


def calibrate(p, params):
    return np.column_stack([(p[:, j] - 3) * scale + 3 + shift for j, (scale, shift) in enumerate(params)])


def predict(bundle, frame):
    X, Z = bundle['features'].transform(frame)
    return prediction_frame(frame, calibrate(bundle['model'].predict(X, Z), bundle['calibration']))
