"""Retrain validation-only model 49, or reproduce both matched comparisons."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '4'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from threadpoolctl import threadpool_limits
from evaluate import TRAITS, score
from extension.train import calibrate, fit, prediction_frame
from supplement.train import fit as fit_initial

SEEDS = (17, 29, 43)
SPLITS = (20261215, 20261216, 20261217)


def partition(train, split):
    """Hold out entire prompts, then remove duplicate texts across partitions."""
    pool, outer = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=split)
                       .split(train, groups=train.prompt_id))
    fit_ix, val_ix = train_test_split(pool, test_size=.1, random_state=split)
    a, b, c = (train.iloc[ix] for ix in (fit_ix, val_ix, outer))
    if not set(c.prompt).isdisjoint(train.iloc[pool].prompt):
        raise ValueError('Held-out prompts appear in the development set.')
    b = b[~b.text.isin(c.text)]
    a = a[~a.text.isin(c.text) & ~a.text.isin(b.text)]
    return tuple(df.reset_index(drop=True) for df in (a, b, c))


def evaluated(frame, values):
    if values.shape != (len(frame), 2) or not np.isfinite(values).all():
        raise ValueError('Invalid prediction array.')
    result = score(frame, prediction_frame(frame, values))
    result['mean'] = {k: float(np.mean([result[t][k] for t in TRAITS]))
                      for k in ('qwk', 'mse', 'exact')}
    return result


def without_continuous(val, model, x, z):
    """Remove the original-space member and repeat only the fixed validation calibration."""
    a = model.padded.predict(x[0], z[0])
    c = model.compact.predict(x[2], z[2])
    raw = a.copy()
    raw[:, 1] = (2 * a[:, 1] + c[:, 1]) / 3

    def qwk(pair, j):
        p = raw.copy()
        p[:, j] = (raw[:, j] - 3) * pair[0] + 3 + pair[1]
        return evaluated(val, p)[TRAITS[j]]['qwk']

    grid = [(s, d) for s in (.8, 1., 1.2, 1.4, 1.6) for d in (-.2, -.1, 0., .1, .2)]
    params = [max(grid, key=lambda pair: qwk(pair, j)) for j in range(2)]
    return raw, calibrate(raw, params), params


def measure(train, val, target, model, seed, split=0):
    """Use inner validation for all choices. Reveal the outer data only for inference."""
    config, engine = {'initial': ('supplement', fit_initial),
                      'retained': ('extension', fit)}[model]
    cfg = json.loads((ROOT / 'configs' / (config + '.json')).read_text(encoding='utf-8'))
    cfg['seed'] = seed
    with redirect_stdout(sys.stderr):
        predicted, bundle = engine(train, val, cfg)
    x, z = bundle['features'].transform(target[['text', 'prompt', 'keywords']])
    raw = bundle['model'].predict(x, z)
    cal = calibrate(raw, bundle['calibration'])
    if not split:
        if not predicted.id.equals(target.id):
            raise ValueError('Validation prediction order changed.')
        np.testing.assert_allclose(cal, predicted[TRAITS], rtol=0, atol=1e-5)
    arrays = dict(raw=raw, calibrated=cal)
    curves = {}
    for row in bundle['curve']:
        curves.setdefault(row.get('member', 'char_wb'), []).append(row)
    epochs = {key: dict(epochs=len(rows), selected=max(rows, key=lambda r: r['val_qwk'])['epoch'])
              for key, rows in curves.items()}
    result = dict(model=model, seed=seed, split=split, epochs=epochs,
                  calibration=bundle['calibration'], train=len(train), validation=len(val),
                  evaluation=len(target), prompts=int(target.prompt_id.nunique()))
    if model == 'retained' and not split:
        arrays['ablated_raw'], arrays['ablated_calibrated'], result['ablated_calibration'] = (
            without_continuous(val, bundle['model'], x, z))
    result['metrics'] = {k: evaluated(target, v) for k, v in arrays.items()}
    print(model, seed, split, 'calibrated mean QWK',
          result['metrics']['calibrated']['mean']['qwk'], flush=True)
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['replay', 'paired'])
    mode = parser.parse_args().mode
    os.chdir(ROOT)
    train, val = [pd.read_json(ROOT / 'data' / (key + '.jsonl'), lines=True)
                  for key in ('train', 'val')]
    if not set(train.text).isdisjoint(val.text):
        raise ValueError('Training and validation texts overlap.')
    if not train.id.is_unique or not val.id.is_unique:
        raise ValueError('Duplicate alignment keys.')
    results = dict(validation=[], group=[])
    if mode == 'replay':
        results['validation'].append(measure(train, val, val, 'retained', 17)[0])
    else:
        from extension.intervals import paired_intervals
        scores = {}
        for seed in SEEDS:
            for name in ('initial', 'retained'):
                row, arrays = measure(train, val, val, name, seed)
                results['validation'].append(row)
                for phase in ('raw', 'calibrated'):
                    scores[seed, name, phase] = arrays[phase]
        results['intervals'] = paired_intervals(val, scores, SEEDS)
        for split in SPLITS:
            a, b, c = partition(train, split)
            for name in ('initial', 'retained'):
                results['group'].append(measure(a, b, c, name, 17, split)[0])
    dest = ROOT / 'runs' / 'extension' / (mode + '.json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(dest)
    if mode == 'paired':
        from extension.tables import tables
        for name, table in tables(results).items():
            table.to_csv(dest.parent / f'extension_{name}.csv', index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
