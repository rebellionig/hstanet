"""Confusion matrix (TP / FP / FN) for the single-class detector.
Detection has no meaningful TN, so the 2x2 matrix shows TN as '-'.
Matching: predictions sorted by score, greedy one-to-one with GT at IoU >= thr."""
import argparse, os
import torch
import torchvision
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.hstanet import HSTANet
from data.dataset import MOT17ClipDataset, collate_fn
from evaluate import decode_predictions

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='checkpoints/base_last.pt')
p.add_argument('--T', type=int, default=4)
p.add_argument('--val', default='MOT17-09-DPM')
p.add_argument('--test', default='MOT17-11-DPM')
p.add_argument('--conf', type=float, default=0.5)
p.add_argument('--nms', type=float, default=0.5)
a = p.parse_args()

DEVICE, IMG = ('cuda' if torch.cuda.is_available() else 'cpu'), 640
ck = torch.load(a.ckpt, map_location=DEVICE)
model = HSTANet(num_classes=1, model_size='n', max_T=ck.get('max_T', 4),
                temporal_mode=ck.get('temporal_mode', 'tam')).to(DEVICE)
model.load_state_dict(ck['model_state']); model.eval()
tag = os.path.splitext(os.path.basename(a.ckpt))[0]


def counts(seq):
    ds = MOT17ClipDataset(root='data/mot17', split='train', T=a.T, img_size=IMG,
                          detector='DPM', stride=4, seq_names=[seq])
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    tot = {0.5: [0, 0, 0], 0.75: [0, 0, 0]}          # TP, FP, FN
    with torch.no_grad():
        for clips, targets in loader:
            preds = model(clips[0:1].to(DEVICE))
            boxes, scores = decode_predictions(preds, img_size=IMG, conf_thresh=a.conf, nms_iou=a.nms)
            gt = targets[0][-1].to(DEVICE)
            gt_xyxy = torchvision.ops.box_convert(gt[:, 1:5] * IMG, 'cxcywh', 'xyxy') if gt.shape[0] else gt.new_zeros(0, 4)
            order = scores.argsort(descending=True)
            boxes = boxes[order].to(DEVICE)
            for thr in tot:
                tp = 0
                if len(boxes) and len(gt_xyxy):
                    iou = torchvision.ops.box_iou(boxes, gt_xyxy)
                    used = torch.zeros(len(gt_xyxy), dtype=torch.bool, device=iou.device)
                    for i in range(len(boxes)):
                        row = iou[i].masked_fill(used, -1)
                        j = int(row.argmax())
                        if row[j] >= thr:
                            used[j] = True; tp += 1
                tot[thr][0] += tp
                tot[thr][1] += len(boxes) - tp
                tot[thr][2] += len(gt_xyxy) - tp
    return tot

fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for col, (name, seq) in enumerate((('val', a.val), ('test', a.test))):
    tot = counts(seq)
    for row, thr in enumerate((0.5, 0.75)):
        tp, fp, fn = tot[thr]
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F = 2 * P * R / max(P + R, 1e-9)
        print(f'{name} {seq} IoU>={thr} conf>={a.conf}: TP={tp} FP={fp} FN={fn}  P={P:.3f} R={R:.3f} F1={F:.3f}')
        ax = axes[row, col]
        m = [[tp, fn], [fp, 0]]
        ax.imshow([[tp, fn], [fp, 0]], cmap='Blues', vmin=0, vmax=max(tp, fn, fp, 1))
        for i in range(2):
            for j in range(2):
                txt = '-' if (i, j) == (1, 1) else str(m[i][j])
                ax.text(j, i, txt, ha='center', va='center', fontsize=16,
                        color='white' if m[i][j] > 0.6 * max(tp, fn, fp, 1) else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['predicted: person', 'predicted: background'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['actual: person', 'actual: background'])
        ax.set_title(f'{name} ({seq})\nIoU>={thr}, conf>={a.conf}  P={P:.2f} R={R:.2f} F1={F:.2f}', fontsize=10)
plt.tight_layout()
os.makedirs('results', exist_ok=True)
out = f'results/confusion_{tag}.png'
plt.savefig(out, dpi=150)
print('saved', out)
