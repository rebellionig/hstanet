"""Zero-shot detections on MOT20 (train sequences with GT) in the same pickle format as dump_dets.py,
so analyze.py works unchanged:  python analyze.py --dets results/dets20 --split MOT20-ALL --ref v2_T4_last
Clips: every --stride-th frame is the LAST frame of a clip of T consecutive frames; frames are stretched to
640x640 (as for MOT17); GT = pedestrians (class 1, mark 1, visibility >= --min_vis) scaled to 640x640."""
import argparse, os, glob, pickle, configparser
import numpy as np
import torch
import cv2

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=''); p.add_argument('--yolo', default='')
p.add_argument('--tag', default='')
p.add_argument('--root', default='data/mot20/train')
p.add_argument('--seqs', nargs='*', default=None, help='default: all sequences with gt/gt.txt')
p.add_argument('--T', type=int, default=4)
p.add_argument('--stride', type=int, default=4)
p.add_argument('--min_vis', type=float, default=0.1)
p.add_argument('--conf', type=float, default=0.01); p.add_argument('--nms', type=float, default=0.5)
a = p.parse_args()
assert bool(a.ckpt) != bool(a.yolo), 'give exactly one of --ckpt / --yolo'
DEV, IMG = ('cuda' if torch.cuda.is_available() else 'cpu'), 640
tag = a.tag or os.path.splitext(os.path.basename(a.ckpt or a.yolo))[0]
if not os.path.isdir(a.root):
    raise SystemExit(f'{a.root} not found. Contents of its parent: {os.listdir(os.path.dirname(a.root) or ".")}')
seqs = a.seqs or sorted(s for s in os.listdir(a.root) if os.path.exists(os.path.join(a.root, s, 'gt', 'gt.txt')))
print('sequences:', seqs)

if a.ckpt:
    from models.hstanet import HSTANet
    from evaluate import decode_predictions
    ck = torch.load(a.ckpt, map_location=DEV)
    model = HSTANet(num_classes=1, model_size='n', max_T=ck.get('max_T', 4),
                    temporal_mode=ck.get('temporal_mode', 'tam'),
                        tam_levels=tuple(ck.get('tam_levels', (0, 1, 2)))).to(DEV)
    model.load_state_dict(ck['model_state']); model.eval()
    def detect(frames):                       # frames: list of T uint8 arrays 640x640x3 RGB
        clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(DEV)
        b, s = decode_predictions(model(clip), img_size=IMG, conf_thresh=a.conf, nms_iou=a.nms)
        return b.detach().cpu().numpy().reshape(-1, 4), s.detach().cpu().numpy().reshape(-1)
else:
    from ultralytics import YOLO
    yolo = YOLO(a.yolo)
    def detect(frames):
        img = torch.from_numpy(frames[-1]).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEV)
        r = yolo.predict(img, imgsz=IMG, conf=a.conf, iou=a.nms, device=DEV, max_det=1000, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)

out, allc = {}, []
for seq in seqs:
    sd = os.path.join(a.root, seq)
    ini = configparser.ConfigParser(); ini.read(os.path.join(sd, 'seqinfo.ini'))
    W, H = int(ini['Sequence']['imWidth']), int(ini['Sequence']['imHeight'])
    files = sorted(glob.glob(os.path.join(sd, 'img1', '*.jpg')))
    g = np.loadtxt(os.path.join(sd, 'gt', 'gt.txt'), delimiter=',')
    g = g[(g[:, 6] == 1) & (g[:, 7] == 1) & (g[:, 8] >= a.min_vis)]
    cache, clips = {}, []
    def load(i):
        if i not in cache:
            cache[i] = cv2.resize(cv2.imread(files[i])[:, :, ::-1], (IMG, IMG))
            if len(cache) > 3 * a.T: cache.pop(min(cache))
        return cache[i]
    with torch.no_grad():
        for t in range(a.T - 1, len(files), a.stride):
            b, s = detect([load(t - a.T + 1 + k) for k in range(a.T)])
            r = g[g[:, 0] == t + 1]
            gxy = np.stack([r[:, 2] * IMG / W, r[:, 3] * IMG / H, (r[:, 2] + r[:, 4]) * IMG / W,
                            (r[:, 3] + r[:, 5]) * IMG / H], 1).astype(np.float32).reshape(-1, 4)
            raw = np.zeros((len(r), 5), np.float32); raw[:, 1:5] = 0   # analyze.py only needs gt_xyxy
            clips.append({'boxes': b.astype(np.float32), 'scores': s.astype(np.float32), 'gt_xyxy': gxy, 'gt_raw': raw})
    out[seq] = clips; allc += clips
    print(f'{tag} {seq}: {len(clips)} clips, GT={sum(len(c["gt_xyxy"]) for c in clips)}, '
          f'GT/clip={sum(len(c["gt_xyxy"]) for c in clips) / max(len(clips), 1):.1f}')
out['MOT20-ALL'] = allc
os.makedirs('results/dets20', exist_ok=True)
pickle.dump(out, open(f'results/dets20/{tag}.pkl', 'wb'))
print('saved', f'results/dets20/{tag}.pkl')
