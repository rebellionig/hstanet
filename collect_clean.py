import json, glob, sys, statistics as st
from scipy import stats

rows = {}
prefix = sys.argv[1] if len(sys.argv) > 1 else 'clean_T4'   # e.g. python collect_clean.py v2_T4
for f in glob.glob(f'results/{prefix}_*_s*.json'):
    r = json.load(open(f))
    rows.setdefault(r['mode'], []).append(r)

KEYS = ['AP50', 'AP75', 'F1_50', 'mAP']
for split in ('val', 'test'):
    print(f'\n=== {split.upper()} ===')
    print('mode   n  ' + '  '.join(f'{k:>14}' for k in KEYS))
    for m in ('last', 'tam', 'mean', 'tam2'):
        rs = rows.get(m, [])
        if not rs: continue
        cells = []
        for k in KEYS:
            xs = [r[split][k] for r in rs]
            cells.append(f'{st.mean(xs):6.2f} +- {st.stdev(xs) if len(xs) > 1 else 0:4.2f}')
        print(f'{m:5} {len(rs)}  ' + '  '.join(cells))
    print('Welch t-test on mAP (first minus second):')
    for a, b in (('tam2', 'last'), ('tam2', 'tam'), ('last', 'tam'), ('mean', 'last')):
        xa = [r[split]['mAP'] for r in rows.get(a, [])]
        xb = [r[split]['mAP'] for r in rows.get(b, [])]
        if len(xa) > 1 and len(xb) > 1:
            t, p = stats.ttest_ind(xa, xb, equal_var=False)
            print(f'  {a} vs {b}: diff={st.mean(xa)-st.mean(xb):+.2f}  t={t:.2f}  p={p:.3f}')
