"""Tracking-level evaluation on a full sequence (all frames): same ByteTrack-style tracker on top of the
detections of different detectors -> IDF1 / MOTA / ID switches + detection flicker.
Usage: python track_eval.py --ckpt checkpoints/v2_T4_last_s0.pt   (or --yolo path/best.pt --tag yolo_v8n_s0)"""
import argparse, os, glob, json, pickle, configparser
import numpy as np
import torch
import cv2
from trackmetrics import run_tracker, mot_metrics, flicker, iou_mat

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=''); p.add_argument('--yolo', default='')
p.add_argument('--tag', default='')
p.add_argument('--seq', default='MOT17-11-DPM')
p.add_argument('--root', default='data/mot17/train')
p.add_argument('--T', type=int, default=4)
p.add_argument('--high', type=float, default=0.5, help='tracker high-confidence threshold')
p.add_argument('--min_vis', type=float, default=0.0, help='GT visibility filter (tune so GT/frame ~ 8.96 on MOT17-11)')
p.add_argument('--nms', type=float, default=0.5)
p.add_argument('--reuse', action='store_true', help='reuse cached detections')
a = p.parse_args()
assert bool(a.ckpt) != bool(a.yolo)
tag = a.tag or os.path.splitext(os.path.basename(a.ckpt or a.yolo))[0]
DEV, IMG = ('cuda' if torch.cuda.is_available() else 'cpu'), 640
sd = os.path.join(a.root, a.seq)
ini = configparser.ConfigParser(); ini.read(os.path.join(sd, 'seqinfo.ini'))
W, H = int(ini['Sequence']['imWidth']), int(ini['Sequence']['imHeight'])
files = sorted(glob.glob(os.path.join(sd, 'img1', '*.jpg')))
N = len(files)
sx, sy = W / IMG, H / IMG
os.makedirs('results/trk', exist_ok=True)
cache = f'results/trk/{tag}_{a.seq}.pkl'

if a.reuse and os.path.exists(cache):
    dets = pickle.load(open(cache, 'rb'))
else:
    frames = np.stack([cv2.resize(cv2.imread(f)[:, :, ::-1], (IMG, IMG)) for f in files])   # N,640,640,3 uint8 RGB
    if a.ckpt:
        from models.hstanet import HSTANet
        from evaluate import decode_predictions
        ck = torch.load(a.ckpt, map_location=DEV)
        model = HSTANet(num_classes=1, model_size='n', max_T=ck.get('max_T', 4),
                        temporal_mode=ck.get('temporal_mode', 'tam'),
                        tam_levels=tuple(ck.get('tam_levels', (0, 1, 2)))).to(DEV)
        model.load_state_dict(ck['model_state']); model.eval()
    else:
        from ultralytics import YOLO
        yolo = YOLO(a.yolo)
    dets = []
    with torch.no_grad():
        for t in range(N):
            if a.ckpt:
                idx = [max(0, t - a.T + 1 + k) for k in range(a.T)]
                clip = torch.from_numpy(frames[idx]).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(DEV)
                b, s = decode_predictions(model(clip), img_size=IMG, conf_thresh=0.01, nms_iou=a.nms)
                b, s = b.detach().cpu().numpy().reshape(-1, 4), s.detach().cpu().numpy().reshape(-1)
            else:
                img = torch.from_numpy(frames[t]).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEV)
                r = yolo.predict(img, imgsz=IMG, conf=0.01, iou=a.nms, device=DEV, verbose=False)[0]
                b, s = r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)
            dets.append((b * np.array([sx, sy, sx, sy]), s))
    pickle.dump(dets, open(cache, 'wb'))

# ---- GT (original resolution), pedestrians only
gt_rows = np.loadtxt(os.path.join(sd, 'gt', 'gt.txt'), delimiter=',')
gt_rows = gt_rows[(gt_rows[:, 6] == 1) & (gt_rows[:, 7] == 1) & (gt_rows[:, 8] >= a.min_vis)]
gt = []
for f in range(1, N + 1):
    r = gt_rows[gt_rows[:, 0] == f]
    gt.append((r[:, 1].astype(int).tolist(), np.stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]], 1).reshape(-1, 4)))
print(f'{tag} {a.seq}: {N} frames, GT/frame = {sum(len(g[0]) for g in gt) / N:.2f} (stride-4 eval set had 8.96)')

# ---- sanity: detection AP50 over all frames (should be close to the clip-based number, ~59 for v2 last)
S, TP, NG = [], [], 0
for (gi, gb), (b, s) in zip(gt, dets):
    o = np.argsort(-s); b, s = b[o], s[o]; NG += len(gi); used = np.zeros(len(gi), bool)
    iou = iou_mat(b, gb)
    for i in range(len(b)):
        tp = False
        if len(gi):
            row = np.where(used, -1, iou[i]); j = int(row.argmax())
            if row[j] >= 0.5: used[j] = True; tp = True
        S.append(s[i]); TP.append(tp)
S, TP = np.array(S), np.array(TP, bool); o = np.argsort(-S); TPc = np.cumsum(TP[o]); FPc = np.cumsum(~TP[o])
rec, prec = TPc / max(NG, 1), TPc / np.maximum(TPc + FPc, 1)
ap50 = np.mean([prec[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 11)]) * 100
print(f'sanity: detection AP50 on all frames = {ap50:.1f}')

hyp = run_tracker(dets, high=a.high)
res = mot_metrics(gt, hyp)
fl, n_fl = flicker(gt, dets, conf=a.high)
res.update({'tag': tag, 'seq': a.seq, 'high': a.high, 'flicker_pct': fl, 'flicker_n': n_fl, 'det_AP50_allframes': ap50})
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()})
json.dump(res, open(f'results/trk/{tag}_{a.seq}_h{a.high}.json', 'w'), indent=1)
