"""Table of tracking results grouped by model (tag without _s<seed>). Usage: python collect_trk.py [high] [seq]"""
import glob, json, re, sys, statistics as st
from scipy import stats
high = sys.argv[1] if len(sys.argv) > 1 else '0.5'
seq = sys.argv[2] if len(sys.argv) > 2 else 'MOT17-11-DPM'
g = {}
for f in glob.glob(f'results/trk/*_{seq}_h{high}.json'):
    r = json.load(open(f)); g.setdefault(re.sub(r'_s\d+$', '', r['tag']), []).append(r)
K = ['HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDsw', 'flicker_pct']
print(f'{seq}, tracker high={high}   (gt_tracks={next(iter(g.values()))[0]["gt_tracks"] if g else "?"})')
print(f'{"model":16s} n ' + ' '.join(f'{k:>16s}' for k in K))
for m, rs in sorted(g.items()):
    cells = [f'{st.mean(r[k] for r in rs):8.2f}+-{(st.stdev(r[k] for r in rs) if len(rs) > 1 else 0):5.2f}' for k in K]
    print(f'{m:16s} {len(rs)} ' + ' '.join(cells))
ref = 'v2_T4_last'
for m in g:
    if m != ref and ref in g and len(g[m]) > 1 and len(g[ref]) > 1:
        for k in ('HOTA', 'AssA', 'IDF1', 'MOTA', 'flicker_pct'):
            t, p = stats.ttest_ind([r[k] for r in g[m]], [r[k] for r in g[ref]], equal_var=False)
            print(f'  {m} vs {ref} {k}: diff={st.mean(r[k] for r in g[m]) - st.mean(r[k] for r in g[ref]):+.2f} p={p:.3f}')
