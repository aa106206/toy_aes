"""Paired 95% intervals for the average validation QWK change across seeds."""
import numpy as np
import pandas as pd

from evaluate import TRAITS, score, to_int


def _terms(gold, values):
    # QWK is 1 - observed squared disagreement / expected disagreement.
    # Sums for a document are reusable when it occurs repeatedly in a draw.
    traits = []
    for j, trait in enumerate(TRAITS):
        p = to_int(values[:, j]).astype(float)
        r, s = np.array(gold[trait + '_raters'].tolist(), float).T
        traits.append(np.column_stack((p, p*p, r, r*r, (p-r)**2, s, s*s, (p-s)**2)))
    return np.stack(traits, axis=1)


def _qwk(total, n):
    p, pp, r, rr, err1, s, ss, err2 = np.moveaxis(total, -1, 0)
    first = 1 - err1 / (pp + rr - 2 * p * r / n)
    second = 1 - err2 / (pp + ss - 2 * p * s / n)
    return (first + second) / 2


def paired_intervals(gold, arrays, seeds, draws=5000):
    """Compare retained minus initial. Every model uses the same sampled documents."""
    labels = list(arrays)
    stat = np.stack([_terms(gold, arrays[k]) for k in labels], axis=1)
    n = len(gold)
    points = dict(zip(labels, _qwk(stat.sum(axis=0), n)))
    for key in labels:
        pred = pd.DataFrame(arrays[key], columns=TRAITS)
        pred['id'] = gold.id.to_numpy()
        reference = score(gold, pred)
        np.testing.assert_allclose(points[key], [reference[t]['qwk'] for t in TRAITS],
                                   rtol=0, atol=2e-12)

    def difference(metrics, phase):
        changes = [metrics[s, 'retained', phase] - metrics[s, 'initial', phase] for s in seeds]
        result = np.mean(changes, axis=0)
        return np.concatenate((result, result.mean(axis=-1, keepdims=True)), axis=-1)

    rows = []
    for unit in ('essay', 'prompt'):
        group = np.arange(n) if unit == 'essay' else pd.factorize(gold.prompt_id)[0]
        count = int(group.max() + 1)
        # Sum whole prompt clusters before sampling, including the document count.
        pool = np.zeros((count, 1 + int(np.prod(stat.shape[1:]))))
        np.add.at(pool, group, np.column_stack((np.ones(n), stat.reshape(n, -1))))
        rng = np.random.default_rng(20261215)
        batches = []
        for i in range(0, draws, 125):
            weights = rng.multinomial(count, np.full(count, 1/count), size=min(125, draws-i))
            pooled = weights @ pool
            batches.append(_qwk(pooled[:, 1:].reshape(len(weights), *stat.shape[1:]),
                                pooled[:, 0, None, None]))
        sim = dict(zip(labels, np.concatenate(batches).transpose(1, 0, 2)))
        for phase in ('raw', 'calibrated'):
            delta = difference(points, phase)
            lo, hi = np.percentile(difference(sim, phase), [2.5, 97.5], axis=0)
            for j, trait in enumerate((*TRAITS, 'mean')):
                rows.append(dict(unit=unit, comparison='seed_mean', phase=phase, trait=trait,
                                 metric='qwk', delta=delta[j], lo=lo[j], hi=hi[j],
                                 draws=draws, groups=count))
    return rows
