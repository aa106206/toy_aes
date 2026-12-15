"""Train on train only, select epochs on val; never loads test."""
import copy
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
from evaluate import TRAITS, score, to_int
from .features import Features
from .neural import Network, ordinal_soft_targets


def prediction_frame(frame, values):
    return pd.DataFrame({'id': frame.id.to_numpy(), **{t: values[:, i] for i, t in enumerate(TRAITS)}})


def mean_qwk(frame, values):
    metrics = score(frame, prediction_frame(frame, values))
    return float(np.mean([metrics[t]['qwk'] for t in TRAITS]))


def feature_data(train, val, cfg):
    # Fit fresh for every split. Only text fields are exposed to the extractor.
    fields = ['text', 'prompt', 'keywords']
    extractor = Features(cfg)
    X, Z = extractor.fit_transform(train[fields])
    V, U = extractor.transform(val[fields])
    return extractor, X, Z, V, U


def _fit_member(train, val, cfg):
    """Select a raw checkpoint, releasing its training matrices before the next fit."""
    extractor, X, Z, V, U = feature_data(train, val, cfg['features'])
    Y = train[TRAITS].to_numpy(np.float32)
    ordinal_targets = None
    if cfg['model'].get('ordinal_weight', 0.):
        raters = np.stack([np.asarray(train[t + '_raters'].tolist()) for t in TRAITS], axis=1)
        ordinal_targets = ordinal_soft_targets(raters)
    model_cfg = dict(cfg['model'], expression_spacing=extractor.spacing_width,
                     prompt_numbers=cfg['features'].get('prompt_numbers', False),
                     content_topics=cfg['features'].get('topic_breadth', False))
    model = Network(X.shape[1], Z.shape[1], model_cfg, Y.mean(axis=0), cfg['seed'])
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
    return extractor, model, model.predict(V, U), curve


@dataclass
class PairedFeatures:
    padded: Features
    continuous: Features
    compact: Features | None = None

    def transform(self, frame):
        x1, z1 = self.padded.transform(frame)
        x2, z2 = self.continuous.transform(frame)
        if self.compact is not None:
            x3, z3 = self.compact.transform(frame)
            return (x1, x2, x3), (z1, z2, z3)
        return (x1, x2), (z1, z2)


@dataclass
class PairedNetwork:
    padded: Network
    continuous: Network
    compact: Network | None = None

    @staticmethod
    def combine(padded, continuous, compact=None):
        # Fixed before training. No clipping or calibration of individual members.
        pair = 2 * padded + continuous
        result = pair / 3
        if compact is not None:
            result[:, 1] = (pair[:, 1] + compact[:, 1]) / 4
        return result

    def predict(self, X, Z):
        return self.combine(self.padded.predict(X[0], Z[0]),
                            self.continuous.predict(X[1], Z[1]),
                            self.compact.predict(X[2], Z[2]) if self.compact is not None else None)


def member_diagnostics(val, padded, continuous):
    """Aggregate diagnostics only. No fitted parameters depend on these values."""
    stats = {}
    for j, trait in enumerate(TRAITS):
        a, b = padded[:, j], continuous[:, j]
        y = val[trait].to_numpy()
        r, s = y - a, y - b
        stats[trait] = {
            'residual_correlation': float(np.corrcoef(r, s)[0, 1]) if r.std() and s.std() else None,
            'mean_absolute_difference': float(np.mean(np.abs(a - b))),
            'rounded_disagreement': float(np.mean(to_int(a) != to_int(b))),
        }
    return stats


def fit(train, val, cfg):
    if cfg.get('compact_specificity') and not cfg.get('continuous_ensemble'):
        raise ValueError('Compact specificity requires the two spacing-sensitive members')
    first = cfg
    if cfg.get('padded_jamo_alternatives'):
        first = dict(cfg, features=dict(cfg['features'], jamo_alternatives=True))
    if cfg.get('padded_distinct_spacing'):
        first = dict(first, features=dict(first['features'], distinct_spacing=True))
    extractor, model, p, curve = _fit_member(train, val, first)
    diagnostics = None
    if cfg.get('continuous_ensemble'):
        if cfg['features']['analyzer'] != 'char_wb':
            raise ValueError('Expected a word-padded first member')
        second = dict(cfg, features=dict(cfg['features'], analyzer='char'))
        other_features, other_model, q, other_curve = _fit_member(train, val, second)
        diagnostics = member_diagnostics(val, p, q)
        extractor = PairedFeatures(extractor, other_features)
        model = PairedNetwork(model, other_model)
        curve = ([dict(row, member='char_wb') for row in curve] +
                 [dict(row, member='char') for row in other_curve])
        compact = None
        if cfg.get('compact_specificity'):
            third = dict(second, features=dict(second['features'], compact_text=True))
            if cfg.get('compact_prompt_numbers'):
                third['features']['prompt_numbers'] = True
            if cfg.get('compact_mask_prompt_phrases'):
                third['features']['mask_prompt_phrases'] = True
            if cfg.get('compact_mask_prompt_svd'):
                if not cfg.get('compact_mask_prompt_phrases'):
                    raise ValueError('Masked compact SVD requires prompt phrase masking')
                third['features']['mask_prompt_svd'] = True
            if cfg.get('compact_presence_skip'):
                third['features']['presence_skip'] = True
            if cfg.get('compact_cross_word_offsets'):
                third['features']['cross_word_offsets'] = True
            extractor.compact, model.compact, compact, third_curve = _fit_member(train, val, third)
            curve.extend(dict(row, member='compact') for row in third_curve)
            diagnostics['pair_vs_compact'] = member_diagnostics(val, model.combine(p, q), compact)
        print(json.dumps({'member_diagnostics': diagnostics}), flush=True)
        p = model.combine(p, q, compact)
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
    if diagnostics is not None:
        bundle['member_diagnostics'] = diagnostics
    return prediction_frame(val, p), bundle


def calibrate(p, params):
    return np.column_stack([(p[:, j] - 3) * scale + 3 + shift for j, (scale, shift) in enumerate(params)])


def predict(bundle, frame):
    X, Z = bundle['features'].transform(frame)
    return prediction_frame(frame, calibrate(bundle['model'].predict(X, Z), bundle['calibration']))
