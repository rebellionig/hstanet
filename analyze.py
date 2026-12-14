"""CPU-only analysis of results/dets/*.pkl:
  1) own mAP (greedy one-to-one matching, 11-point AP) per group, pooled over clips
  2) recall by GT size (and by visibility if --vis_col is given), at conf>=0.01 and conf>=0.5
  3) block-bootstrap 95% CI over clips for mAP, and PAIRED differences vs --ref.
Group = tag without the trailing _s<seed>. Seeds of a group are averaged."""
import argparse, glob, os, pickle, re, csv
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--dets', default='results/dets')
p.add_argument('--split', default='MOT17-11-DPM', help='sequence to analyse (test by default)')
p.add_argument('--ref', default='clean_T4_last')
p.add_argument('--img', type=int, default=640)
p.add_argument('--block', type=int, default=10, help='bootstrap block length in clips')
p.add_argument('--n_boot', type=int, default=1000)
p.add_argument('--vis_col', type=int, default=-1, help='GT column holding visibility (0..1), if any')
p.add_argument('--groups', nargs='*', default=None, help='restrict to these groups')
a = p.parse_args()
rng = np.random.default_rng(0)


def iou_mat(b, g):
    x1 = np.maximum(b[:, None, 0], g[None, :, 0]); y1 = np.maximum(b[:, None, 1], g[None, :, 1])
    x2 = np.minimum(b[:, None, 2], g[None, :, 2]); y2 = np.minimum(b[:, None, 3], g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    return inter / np.maximum(ab[:, None] + ag[None] - inter, 1e-9)


def match(c, thr, min_score=0.0):
    keep = c['scores'] >= min_score
    b, s, g = c['boxes'][keep], c['scores'][keep], c['gt_xyxy']
    o = np.argsort(-s); b, s = b[o], s[o]
    tp = np.zeros(len(s), bool); used = np.zeros(len(g), bool)
    if len(b) and len(g):
        iou = iou_mat(b, g)
        for i in range(len(b)):
            row = np.where(used, -1, iou[i]); j = int(row.argmax())
            if row[j] >= thr:
                used[j] = True; tp[i] = True
    return s, tp, used


def ap11(scores, tp, ngt):
    if ngt == 0:
        return 0.0
    o = np.argsort(-scores); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    rec = ctp / ngt; prec = ctp / np.maximum(ctp + cfp, 1)
    return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0
                          for t in np.linspace(0, 1, 11)]))


def prep(clips):
    d = {'s': [], 'tp50': [], 'tp75': [], 'ngt': []}
    for c in clips:
        s, t50, _ = match(c, 0.5); _, t75, _ = match(c, 0.75)
        d['s'].append(s); d['tp50'].append(t50); d['tp75'].append(t75); d['ngt'].append(len(c['gt_xyxy']))
    return d


def mAP_idx(d, idx):
    s = np.concatenate([d['s'][i] for i in idx]); n = sum(d['ngt'][i] for i in idx)
    a50 = ap11(s, np.concatenate([d['tp50'][i] for i in idx]), n)
    a75 = ap11(s, np.concatenate([d['tp75'][i] for i in idx]), n)
    return a50 * 100, a75 * 100, (a50 + a75) * 50


# ---- load
runs = {}
for f in sorted(glob.glob(os.path.join(a.dets, '*.pkl'))):
    tag = os.path.splitext(os.path.basename(f))[0]
    g = re.sub(r'_s\d+$', '', tag)
    if a.groups and g not in a.groups:
        continue
    data = pickle.load(open(f, 'rb'))
    if a.split in data:
        runs.setdefault(g, []).append((tag, data[a.split]))
assert runs, 'no detection files found'
n_clips = len(next(iter(runs.values()))[0][1])
assert all(len(r[1]) == n_clips for rs in runs.values() for r in rs), 'clip counts differ between runs'
print(f'split {a.split}: {n_clips} clips; groups: ' + ', '.join(f'{g}(n={len(r)})' for g, r in runs.items()))

# ---- 1) mAP pooled
prepped = {g: [prep(c) for _, c in rs] for g, rs in runs.items()}
full = list(range(n_clips))
print('\n== mAP (own matcher, pooled; mean over seeds) ==')
for g, ds in prepped.items():
    v = np.array([mAP_idx(d, full) for d in ds])
    print(f'{g:28s} AP50 {v[:,0].mean():6.2f}  AP75 {v[:,1].mean():6.2f}  mAP {v[:,2].mean():6.2f}  (+-{v[:,2].std():.2f} over seeds)')

# ---- 2) recall by size / visibility
def bins_for(c):
    g = c['gt_xyxy']
    sz = np.sqrt(np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)) if len(g) else np.zeros(0)
    out = {'size': np.digitize(sz, [24, 48, 96])}          # 0:<24 1:24-48 2:48-96 3:>96 px (sqrt area @640)
    if a.vis_col >= 0 and len(g):
        out['vis'] = np.digitize(c['gt_raw'][:, a.vis_col], [0.4, 0.7])   # 0:<0.4 1:0.4-0.7 2:>0.7
    return out

names = {'size': ['<24px', '24-48px', '48-96px', '>96px'], 'vis': ['vis<0.4', 'vis0.4-0.7', 'vis>0.7']}
ref_clips = next(iter(runs.values()))[0][1]
bins = [bins_for(c) for c in ref_clips]
rows = []
for kind in [k for k in ('size', 'vis') if any(k in b for b in bins)]:
    for conf in (0.01, 0.5):
        print(f'\n== recall@IoU0.5 by {kind}, conf>={conf} (mean over seeds) ==')
        print(f'{"group":28s} ' + ' '.join(f'{n:>11s}' for n in names[kind]))
        cnt = np.zeros(len(names[kind]), int)
        for b in bins:
            if kind in b:
                cnt += np.bincount(b[kind], minlength=len(cnt))
        print(f'{"(n GT)":28s} ' + ' '.join(f'{x:11d}' for x in cnt))
        for g, rs in runs.items():
            rec = []
            for _, clips in rs:
                hit = np.zeros(len(cnt)); 
                for c, b in zip(clips, bins):
                    if kind in b and len(b[kind]):
                        _, _, used = match(c, 0.5, conf)
                        hit += np.bincount(b[kind][used], minlength=len(cnt))
                rec.append(hit / np.maximum(cnt, 1))
            rec = np.mean(rec, 0) * 100
            print(f'{g:28s} ' + ' '.join(f'{x:11.1f}' for x in rec))
            rows.append([kind, conf, g] + list(np.round(rec, 2)))

# ---- 3) block bootstrap (paired: same resampled clips for all groups/seeds)
L = min(a.block, n_clips)
nb = int(np.ceil(n_clips / L))
boot = {g: [] for g in prepped}
for _ in range(a.n_boot):
    starts = rng.integers(0, n_clips - L + 1, nb)
    idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n_clips]
    for g, ds in prepped.items():
        boot[g].append(np.mean([mAP_idx(d, idx)[2] for d in ds]))
boot = {g: np.array(v) for g, v in boot.items()}
print(f'\n== block bootstrap ({a.n_boot} resamples, block={L} clips): mAP 95% CI ==')
for g, v in boot.items():
    print(f'{g:28s} {v.mean():6.2f}  [{np.percentile(v, 2.5):6.2f}, {np.percentile(v, 97.5):6.2f}]')
if a.ref in boot:
    print(f'\n== paired difference vs {a.ref} (mAP points) ==')
    for g, v in boot.items():
        if g == a.ref:
            continue
        d = v - boot[a.ref]
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = 'significant' if (lo > 0 or hi < 0) else 'CI includes 0'
        print(f'{g:28s} {d.mean():+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  {verdict}')
os.makedirs('results', exist_ok=True)
with open(f'results/analysis_{a.split}.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['kind', 'conf', 'group'] + ['bin0', 'bin1', 'bin2', 'bin3']); w.writerows(rows)
