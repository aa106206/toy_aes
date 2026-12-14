"""Fresh-checkout reproduction of the fixed final model; no controller required.

train freezes a new local bundle before test. test uses that bundle without fitting.
Never overwrite existing runs or select configurations from test results.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4'
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from baseline import surface_matrix
from evaluate import TRAITS, score
from src.train import fit, predict, prediction_frame


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['train','test'])
    ap.add_argument('--out',type=Path,default=Path('runs/reproduction'))
    args=ap.parse_args()
    out=args.out
    manifest=out/'manifest.json'
    if args.stage=='train':
        if out.exists():
            raise RuntimeError('Output directory already exists; preserve it and choose a new --out.')
        def protect(event,values):
            if event=='open' and isinstance(values[0],(str,bytes,os.PathLike)):
                p=Path(os.fsdecode(values[0])).resolve()
                if p in (ROOT/'data/test.jsonl',ROOT/'data/stats.json'):
                    raise PermissionError('Training cannot read test/statistics')
        sys.addaudithook(protect)
        cfg=json.loads(Path('configs/current.json').read_text())
        assert cfg['seed']==17 and cfg['model']['epochs']==36
        train=pd.read_json('data/train.jsonl',lines=True)
        val=pd.read_json('data/val.jsonl',lines=True)
        assert not set(train.text)&set(val.text)
        out.mkdir(parents=True)
        pred,bundle=fit(train,val,cfg)
        bundles={'final':bundle,'constant':{'mean':train[TRAITS].mean().to_numpy()}}
        sc=StandardScaler().fit(surface_matrix(train))
        X=sc.transform(surface_matrix(train))
        bundles['surface']={'scaler':sc,'models':{t:Ridge(alpha=1.).fit(X,train[t]) for t in TRAITS}}
        vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(1,3),min_df=5,sublinear_tf=True,max_features=200000)
        X=vec.fit_transform(train.text)
        bundles['tfidf']={'vec':vec,'models':{t:Ridge(alpha=3.).fit(X,train[t]) for t in TRAITS}}
        files=[]
        for name,b in bundles.items():
            p=out/f'{name}.pkl'
            with p.open('wb') as f: pickle.dump(b,f,protocol=5)
            files.append(p)
        pred.to_csv(out/'val.csv',index=False)
        (out/'val_metrics.json').write_text(json.dumps(score(val,pred),indent=2))
        files += [Path(p) for p in ('src/train.py','src/features.py','src/neural.py','evaluate.py','baseline.py','prepare.py','configs/current.json','requirements.txt','scripts/reproduce.py')]
        m={'phase':'FROZEN_PRE_TEST','timestamp_utc':datetime.now(timezone.utc).isoformat(),
           'config':cfg,'calibration':bundle['calibration'],'models':list(bundles),
           'test_plan':'Evaluate fixed four models, unchanged evaluator, ci=1000; never tune on test.',
           'files_sha256':{str(p):sha(p) for p in files}}
        manifest.write_text(json.dumps(m,indent=2))
        print('Frozen reproduction manifest:',manifest)
    else:
        m=json.loads(manifest.read_text())
        assert m['phase']=='FROZEN_PRE_TEST'
        for p,h in m['files_sha256'].items(): assert sha(p)==h,p
        if (out/'test_complete.json').exists():
            print('Evaluation already completed; no test reopening or overwrite.')
            return
        test=pd.read_json('data/test.jsonl',lines=True)
        inputs=test.drop(columns=TRAITS+[t+'_raters' for t in TRAITS])
        results={}
        for name in m['models']:
            with (out/f'{name}.pkl').open('rb') as f: b=pickle.load(f)
            if name=='final': p=predict(b,inputs)
            else:
                if name=='constant': values=np.tile(b['mean'],(len(inputs),1))
                else:
                    X=b['scaler'].transform(surface_matrix(inputs)) if name=='surface' else b['vec'].transform(inputs.text)
                    values=np.column_stack([b['models'][t].predict(X) for t in TRAITS])
                p=prediction_frame(inputs,values)
            p[TRAITS]=p[TRAITS].clip(1,5)
            dest=out/f'{name}_test.csv'
            p.to_csv(dest,index=False)
            text=subprocess.check_output([sys.executable,'evaluate.py','--pred',str(dest),'--gold','data/test.jsonl','--ci','1000','--json'],text=True)
            (out/f'{name}_test_metrics.json').write_text(text)
            results[name]=json.loads(text)
        (out/'test_complete.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=4): main()
