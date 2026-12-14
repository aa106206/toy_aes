"""Reproduce fixed comparisons and the validation-only extension. No test split."""
import argparse
import json
import os
import sys
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '4'

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from threadpoolctl import threadpool_limits
from evaluate import TRAITS, score, to_int
from src.features import prompt_relation_features
from src.finalization import fit_control, remove_overlap, fast_qwk
from src.train import predict, prediction_frame
from supplement.train import fit as fit_supplement


def measure(train, val, evaluation, name, seed=17):
    extra = name in ('supplement', 'without_gate')
    cfg = json.loads(Path('configs/supplement.json' if extra else 'configs/current.json').read_text())
    cfg['seed'] = seed
    if extra:
        cfg['model']['expression_context_gate'] = name != 'without_gate'
        _, bundle = fit_supplement(train, val, cfg)
    else:
        if name == 'shared':
            cfg['model']['independent_hidden'] = False
        if name == 'jamo':
            cfg['features']['jamo'] = True
        if name == 'no_sparse':
            cfg['model']['sparse_skip'] = False
        if name == 'huber':
            cfg['model']['loss'] = 'huber'
        columns = {'no_novelty': (-2, -1), 'no_relations': (-4, -3, -2, -1)}.get(name, ())
        _, bundle = fit_control(train, val, cfg, columns)

    # Raters are used only as training targets and for evaluation.
    inputs = evaluation[['id', 'text', 'prompt', 'keywords']]
    pred = predict(bundle, inputs)
    raw = bundle['model'].predict(*bundle['features'].transform(inputs))
    metrics = score(evaluation, pred)
    result = dict(model=name, seed=seed, calibrated=metrics,
                  raw=score(evaluation, prediction_frame(inputs, raw)),
                  selected_epoch=max(bundle['curve'], key=lambda x: x['val_qwk'])['epoch'])
    print(name, seed, 'mean QWK', np.mean([metrics[t]['qwk'] for t in TRAITS]))
    return result, pred[TRAITS].to_numpy()


def bootstrap(val, a, b, seed, n):
    """Difference a minus b in QWK using paired prompt resampling."""
    groups = [np.flatnonzero(val.prompt_id.to_numpy() == p) for p in sorted(val.prompt_id.unique())]
    raters = [np.asarray(val[t + '_raters'].tolist()) for t in TRAITS]
    a, b = to_int(a), to_int(b)
    rng = np.random.default_rng(seed)
    diff = []
    for _ in range(n):
        ix = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        row = [np.mean([fast_qwk(a[ix, j], r) - fast_qwk(b[ix, j], r)
                        for r in raters[j][ix].T]) for j in range(2)]
        diff.append([*row, np.mean(row)])
    return dict(zip([*TRAITS, 'mean'], np.percentile(diff, [2.5, 97.5], axis=0).T.tolist()))


def describe(train, val, predictions):
    output = {'train_trait_correlation': float(train[TRAITS].corr().iloc[0, 1]),
              'rater_agreement': {}, 'groups': {}, 'rater_gap': {}}
    features = np.array([prompt_relation_features(r) for r in val.to_dict('records')])
    words = val.text.str.split().str.len().to_numpy()
    for group, mask in [('2', val.content_2 == 2), ('4+', val.content_2 >= 4)]:
        output['groups'][group] = dict(n=int(mask.sum()), words=float(words[mask].mean()),
                                      coverage=float(features[mask, 0].mean()),
                                      novelty=float(features[mask, 2].mean()))
    for t in TRAITS:
        pairs = np.array(train[t + '_raters'].tolist())
        output['rater_agreement'][t] = float(np.mean(pairs[:, 0] == pairs[:, 1]))
        r = np.array(val[t + '_raters'].tolist())
        gap = np.minimum(np.abs(r[:, 0] - r[:, 1]), 2)
        output['rater_gap'][t] = {}
        for g in range(3):
            idx = gap == g
            output['rater_gap'][t][str(g)] = score(val[idx], prediction_frame(val[idx], predictions[idx]))[t]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['supplement', 'controls', 'followup'])
    mode = parser.parse_args().study
    train, val = [pd.read_json(f'data/{s}.jsonl', lines=True) for s in ('train', 'val')]
    assert not set(train.text).intersection(val.text)
    results = {'validation': [], 'group': [], 'prompt_bootstrap': {}}
    predictions = {}

    def run(name, seed=17):
        result, values = measure(train, val, val, name, seed)
        results['validation'].append(result)
        if seed == 17:
            predictions[name] = values

    if mode == 'supplement':
        run('supplement')
    elif mode == 'controls':
        for seed in (17, 29, 43):
            for name in ('full', 'shared', 'no_novelty'):
                run(name, seed)
        for name in ('no_relations', 'huber', 'jamo', 'no_sparse'):
            run(name)
        results['description'] = describe(train, val, predictions['full'])
        for name in ('shared', 'no_novelty'):
            results['prompt_bootstrap']['full_minus_' + name] = bootstrap(
                val, predictions['full'], predictions[name], 2026, 1000)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=2026)
                      .split(train, groups=train.prompt_id))
        outer = train.iloc[te].reset_index(drop=True)
        development, _ = remove_overlap(train.iloc[tr], outer)
        inner, selection = train_test_split(development, test_size=.1, random_state=2026)
        variants = ('full', 'shared', 'no_novelty')
    else:
        run('full')
        for seed in (17, 29, 43):
            run('supplement', seed)
        run('without_gate')
        results['prompt_bootstrap']['supplement_minus_full'] = bootstrap(
            val, predictions['supplement'], predictions['full'], 20261211, 2000)
        rng = np.random.default_rng(20261211)
        groups = np.array(sorted(train.prompt_id.unique()))
        rng.shuffle(groups)
        mask = train.prompt_id.isin(groups[:int(np.ceil(.2 * len(groups)))])
        outer = train[mask].reset_index(drop=True)
        development = train[~mask].reset_index(drop=True)
        order = rng.permutation(len(development))
        n = int(np.ceil(.1 * len(order)))
        selection = development.iloc[order[:n]]
        inner = development.iloc[order[n:]]
        variants = ('full', 'supplement')
    if mode != 'supplement':
        selection, _ = remove_overlap(selection, outer)
        inner, _ = remove_overlap(inner, pd.concat([selection, outer]))
        assert not set(inner.prompt_id).intersection(outer.prompt_id)
        results['split_sizes'] = [len(inner), len(selection), len(outer)]
        for name in variants:
            results['group'].append(measure(inner, selection, outer, name)[0])
    dest = Path('runs') / f'{mode}.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results, indent=2, allow_nan=False))
    print(dest)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
