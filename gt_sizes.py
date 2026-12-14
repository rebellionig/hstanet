"""Distribution of GT object size (sqrt(w*h) in px at 640) on the train sequences:
helps pick --size_t for --assign size."""
import os, numpy as np
from torch.utils.data import DataLoader
from data.dataset import collate_fn
from train_clean import make_ds
root = 'data/mot17/train'
seqs = [s for s in sorted(os.listdir(root)) if s.endswith('DPM') and s not in ('MOT17-09-DPM', 'MOT17-11-DPM')]
ds = make_ds(seqs, 4, 640)
sz = []
for clips, targets in DataLoader(ds, batch_size=1, collate_fn=collate_fn, num_workers=0):
    g = targets[0][-1]
    if g.shape[0]:
        sz += (np.sqrt(g[:, 3].numpy() * g[:, 4].numpy()) * 640).tolist()
sz = np.array(sz)
print('n GT', len(sz), ' quantiles 10/25/50/75/90/99:', np.percentile(sz, [10, 25, 50, 75, 90, 99]).round(1))
for t1, t2 in ((24, 48), (32, 64), (32, 96), (48, 96)):
    print(f'thresholds {t1},{t2}: P3 {np.mean(sz<t1):.2f}  P4 {np.mean((sz>=t1)&(sz<t2)):.2f}  P5 {np.mean(sz>=t2):.2f}')
