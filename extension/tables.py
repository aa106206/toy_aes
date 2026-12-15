"""Produce validation and held-prompt report tables from the 12 paired fits."""
import json

import numpy as np
import pandas as pd

from evaluate import TRAITS

METRICS = ('qwk', 'mse', 'exact')
ROWS = (*TRAITS, 'mean')


def tables(results):
    """Average metrics over runs, without averaging predictions across seeds."""
    values, fits = {}, []
    for key, scope in (('validation', 'val'), ('group', 'outer')):
        for run in results[key]:
            case = run['split'] or run['seed']
            epochs = run['epochs']
            summary = ' '.join(f"{k}={v['epochs']}/{v['selected']}" for k, v in epochs.items())
            fits.append(dict(scope=scope, split=run['split'], seed=run['seed'], model=run['model'],
                             train=run['train'], validation=run['validation'],
                             evaluation=run['evaluation'], prompts=run['prompts'],
                             members=len(epochs), trained_selected=summary,
                             calibration=json.dumps(run['calibration']),
                             ablated_calibration=json.dumps(run.get('ablated_calibration'))))
            for name, row in run['metrics'].items():
                model = 'ablated' if name.startswith('ablated_') else run['model']
                phase = name.removeprefix('ablated_')
                values[scope, case, model, phase] = np.array([[row[t][m] for m in METRICS]
                                                              for t in ROWS])
    for scope, model, phase in dict.fromkeys((s, m, p) for s, _, m, p in values):
        group = [v for (s, _, m, p), v in values.items() if (s, m, p) == (scope, model, phase)]
        values[scope, 'mean', model, phase] = np.mean(group, axis=0)
    for (scope, case, model, phase), v in list(values.items()):
        if model in ('initial', 'ablated'):
            values[scope, case, 'retained_minus_' + model, phase] = (
                values[scope, case, 'retained', phase] - v)
    metrics = [dict(scope=scope, case=str(case), model=model, phase=phase, trait=t,
                    **dict(zip(METRICS, row)))
               for (scope, case, model, phase), v in values.items() for t, row in zip(ROWS, v)]
    return {'metrics': pd.DataFrame(metrics), 'fits': pd.DataFrame(fits),
            'intervals': pd.DataFrame(results['intervals'])}
