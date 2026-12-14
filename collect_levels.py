# python collect_levels.py  -> test/val mAP by TAM v2 levels (mean±std over seeds) + Welch p vs 'last'
import json, glob, collections, numpy as np
from scipy import stats
G = collections.defaultdict(list)
for f in glob.glob('results/lv_*_s*.json') + glob.glob('results/v2_T4_tam2_s*.json') + glob.glob('results/v2_T4_last_s*.json'):
    if f.endswith('_history.json'): continue
    r = json.load(open(f))
    key = 'last (no temporal)' if r['mode'] == 'last' else 'tam2 P' + '+P'.join(str(int(x)+3) for x in str(r.get('tam_levels', '0,1,2')).split(','))
    G[key].append((r['val']['mAP'], r['test']['mAP']))
base = [t for _, t in G.get('last (no temporal)', [])]
print(f"{'config':22s} n  val mAP        test mAP      p vs last")
for k in sorted(G):
    v = np.array([a for a, _ in G[k]]); t = np.array([b for _, b in G[k]])
    p = stats.ttest_ind(t, base, equal_var=False).pvalue if base and k != 'last (no temporal)' and len(t) > 1 else float('nan')
    print(f'{k:22s} {len(t)}  {v.mean():5.2f}±{v.std(ddof=1) if len(v)>1 else 0:4.2f}  {t.mean():5.2f}±{t.std(ddof=1) if len(t)>1 else 0:4.2f}  {p:.2f}')
