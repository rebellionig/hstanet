"""Export the SAME frames/labels that HSTANet is supervised on (last frame of each stride-4 clip,
same preprocessing, same GT filter) to Ultralytics format. Test sequence is NOT exported."""
import os, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from data.dataset import collate_fn
from train_clean import make_ds

p = argparse.ArgumentParser()
p.add_argument('--val', default='MOT17-09-DPM')
p.add_argument('--test', default='MOT17-11-DPM')
p.add_argument('--out', default='yolo_data')
a = p.parse_args()
try:
    import cv2
    def save(path, img): cv2.imwrite(path, img[:, :, ::-1])      # RGB -> BGR
except ImportError:
    from PIL import Image
    def save(path, img): Image.fromarray(img).save(path)

root = 'data/mot17/train'
all_seq = sorted(s for s in os.listdir(root) if s.endswith('DPM'))
train_seq = [s for s in all_seq if s not in (a.val, a.test)]
for split, seqs in (('train', train_seq), ('val', [a.val])):
    os.makedirs(f'{a.out}/images/{split}', exist_ok=True); os.makedirs(f'{a.out}/labels/{split}', exist_ok=True)
    n = ng = 0
    for seq in seqs:
        ds = make_ds([seq], 4, 640)
        for i, (clips, targets) in enumerate(DataLoader(ds, batch_size=1, collate_fn=collate_fn, num_workers=0)):
            img = clips[0, -1]                                   # [3,H,W]
            if float(img.min()) < -0.01 or float(img.max()) > 1.01:
                raise SystemExit(f'frames are not in 0..1 (min {float(img.min()):.2f}, max {float(img.max()):.2f}): '
                                 'tell me how the dataset normalises images')
            arr = (img.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            name = f'{seq}_{i:05d}'
            save(f'{a.out}/images/{split}/{name}.jpg', np.ascontiguousarray(arr))
            g = targets[0][-1]
            with open(f'{a.out}/labels/{split}/{name}.txt', 'w') as f:
                for r in g.numpy():
                    cx, cy, w, h = np.clip(r[1:5], 0, 1)
                    if w > 0 and h > 0:
                        f.write(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n'); ng += 1
            n += 1
    print(f'{split}: {n} images, {ng} boxes, sequences {seqs}')
with open(f'{a.out}/data.yaml', 'w') as f:
    f.write(f'path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n')
print('wrote', f'{a.out}/data.yaml')
