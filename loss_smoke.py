"""CPU smoke test of both assignment modes (random tensors, checks shapes + backward)."""
import torch
from train_clean import HSTANetLoss

torch.manual_seed(0)
B = 2
preds = [torch.randn(B, n, 6, requires_grad=True) for n in (6400, 1600, 400)]
# targets[b][-1] -> [n_gt, 5] = (cls, cx, cy, w, h), normalized
targets = [[torch.tensor([[0, .3, .4, .1, .3], [0, .7, .6, .08, .25]])],
           [torch.zeros(0, 5)]]
for mode in ('perscale', 'joint'):
    for p in preds:
        p.grad = None
    loss, bl, cl = HSTANetLoss(assign=mode)(preds, targets)
    loss.backward()
    print(mode, 'loss', round(loss.item(), 4), 'box', round(bl.item(), 4), 'cls', round(cl.item(), 4),
          'grad ok', all(p.grad is not None and torch.isfinite(p.grad).all() for p in preds))
