"""Run a detector over val/test clips and save per-clip detections + GT to results/dets/<tag>.pkl.
Works for HSTANet checkpoints (--ckpt) and Ultralytics YOLO weights (--yolo).
Both use the SAME clips (T=4 dataset, last frame) and the SAME GT, so metrics are comparable."""
import argparse, os, pickle
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from data.dataset import MOT17ClipDataset, collate_fn

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='')
p.add_argument('--yolo', default='')
p.add_argument('--tag', default='')
p.add_argument('--seqs', nargs='+', default=['MOT17-09-DPM', 'MOT17-11-DPM'])
p.add_argument('--T', type=int, default=4)
p.add_argument('--conf', type=float, default=0.01)
p.add_argument('--nms', type=float, default=0.5)
a = p.parse_args()
assert bool(a.ckpt) != bool(a.yolo), 'give exactly one of --ckpt / --yolo'
DEVICE, IMG = ('cuda' if torch.cuda.is_available() else 'cpu'), 640
tag = a.tag or os.path.splitext(os.path.basename(a.ckpt or a.yolo))[0]

if a.ckpt:
    from models.hstanet import HSTANet
    from evaluate import decode_predictions
    ck = torch.load(a.ckpt, map_location=DEVICE)
    model = HSTANet(num_classes=1, model_size='n', max_T=ck.get('max_T', 4),
                    temporal_mode=ck.get('temporal_mode', 'tam')).to(DEVICE)
    model.load_state_dict(ck['model_state']); model.eval()

    def detect(clips):
        preds = model(clips.to(DEVICE))
        b, s = decode_predictions(preds, img_size=IMG, conf_thresh=a.conf, nms_iou=a.nms)
        return b.detach().cpu().numpy().reshape(-1, 4), s.detach().cpu().numpy().reshape(-1)
else:
    from ultralytics import YOLO
    yolo = YOLO(a.yolo)

    def detect(clips):
        img = clips[0, -1:].to(DEVICE).float()          # [1,3,H,W], 0..1, same frame HSTANet predicts
        r = yolo.predict(img, imgsz=IMG, conf=a.conf, iou=a.nms, device=DEVICE, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)

out = {}
for seq in a.seqs:
    ds = MOT17ClipDataset(root='data/mot17', split='train', T=a.T, img_size=IMG,
                          detector='DPM', stride=4, seq_names=[seq])
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    clips_out = []
    with torch.no_grad():
        for clips, targets in loader:
            boxes, scores = detect(clips[0:1])
            gt = targets[0][-1].cpu()
            if gt.shape[0]:
                gxy = torchvision.ops.box_convert(gt[:, 1:5] * IMG, 'cxcywh', 'xyxy').numpy()
            else:
                gxy = np.zeros((0, 4), dtype=np.float32)
            clips_out.append({'boxes': boxes.astype(np.float32), 'scores': scores.astype(np.float32),
                              'gt_xyxy': gxy.astype(np.float32), 'gt_raw': gt.numpy()})
    out[seq] = clips_out
    ncols = clips_out[0]['gt_raw'].shape[1] if clips_out else 0
    print(f'{tag} {seq}: {len(clips_out)} clips, GT={sum(len(c["gt_xyxy"]) for c in clips_out)}, '
          f'gt columns={ncols}')
os.makedirs('results/dets', exist_ok=True)
with open(f'results/dets/{tag}.pkl', 'wb') as f:
    pickle.dump(out, f)
print('saved', f'results/dets/{tag}.pkl')
