"""Add HOTA / DetA / AssA / LocA to the existing tracking results WITHOUT re-running any detector.
Reads cached detections results/trk/<tag>_<seq>.pkl (written by track_eval.py), re-runs the same tracker and GT
filtering as track_eval.py, and merges the new fields into results/trk/<tag>_<seq>_h<high>.json.
Usage: python hota_all.py [--seq MOT17-11-DPM] [--high 0.5] [--min_vis 0.1] [--root data/mot17/train]"""
import argparse, glob, json, os, pickle, configparser
import numpy as np
from trackmetrics import run_tracker, mot_metrics, hota_metrics

p = argparse.ArgumentParser()
p.add_argument('--seq', default='MOT17-11-DPM'); p.add_argument('--root', default='data/mot17/train')
p.add_argument('--high', type=float, default=0.5); p.add_argument('--min_vis', type=float, default=0.1)
a = p.parse_args()
sd = os.path.join(a.root, a.seq)
N = len(glob.glob(os.path.join(sd, 'img1', '*.jpg')))
rows = np.loadtxt(os.path.join(sd, 'gt', 'gt.txt'), delimiter=',')
rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1) & (rows[:, 8] >= a.min_vis)]
gt = []
for f in range(1, N + 1):
    r = rows[rows[:, 0] == f]
    gt.append((r[:, 1].astype(int).tolist(), np.stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]], 1).reshape(-1, 4)))
print(f'{a.seq}: {N} frames, GT/frame = {sum(len(g[0]) for g in gt) / N:.2f}')
for f in sorted(glob.glob(f'results/trk/*_{a.seq}.pkl')):
    tag = os.path.basename(f)[:-len(f'_{a.seq}.pkl')]
    jf = f'results/trk/{tag}_{a.seq}_h{a.high}.json'
    if not os.path.exists(jf):
        print('skip (no json):', tag); continue
    dets = pickle.load(open(f, 'rb'))
    hyp = run_tracker(dets, high=a.high)
    old = json.load(open(jf)); new = mot_metrics(gt, hyp)
    chk = abs(new['IDF1'] - old['IDF1']) < 0.05 and abs(new['MOTA'] - old['MOTA']) < 0.05   # same tracker/GT as before?
    res = hota_metrics(gt, hyp)
    old.update(res); json.dump(old, open(jf, 'w'), indent=1)
    print(f"{tag:20s} HOTA {res['HOTA']:.2f} DetA {res['DetA']:.2f} AssA {res['AssA']:.2f} LocA {res['LocA']:.2f}"
          f"   IDF1/MOTA reproduced: {'yes' if chk else 'NO (check --min_vis/--high)'}")
