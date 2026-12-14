# python collect_loso.py -> per-fold test mAP last vs tam2 (mean over seeds) and mean difference over folds
import json, glob, collections, numpy as np
from scipy import stats
D = collections.defaultdict(list)
for f in glob.glob('results/lo_*_T4_*_s*.json'):
    if f.endswith('_history.json'): continue
    r = json.load(open(f))
    if r['mode'] in ('last', 'tam2'):
        D[(r['test_seq'], r['mode'])].append(r['test']['mAP'])
folds = sorted({k[0] for k in D})
print(f"{'test fold':14s} {'last':>14s} {'tam2':>14s} {'diff':>7s}")
diffs = []
for s in folds:
    a, b = np.array(D[(s, 'last')]), np.array(D[(s, 'tam2')])
    if len(a) and len(b):
        diffs.append(b.mean() - a.mean())
        print(f'{s:14s} {a.mean():6.2f} (n={len(a)}) {b.mean():6.2f} (n={len(b)}) {diffs[-1]:+7.2f}')
if len(diffs) > 1:
    d = np.array(diffs)
    print(f'mean diff tam2-last over {len(d)} folds: {d.mean():+.2f}  (sign: {int((d>0).sum())}/{len(d)} folds positive)')
