"""Clean protocol: train on TRAIN sequences, pick the epoch on VAL, report on TEST.
No sequence of val/test may be seen by the initial checkpoint (guarded below)."""
import os, time, json, csv, argparse
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from models.hstanet import HSTANet, load_with_pe_expand
from data.dataset import MOT17ClipDataset, collate_fn
from models.matcher import box_cxcywh_to_xyxy, decode_scale, hungarian_match
from evaluate import evaluate


class HSTANetLoss(nn.Module):
    def __init__(self, lambda_box=5.0, lambda_cls=1.0, assign='perscale', k=1, size_t=(32, 64), img=640, obj_iou=False):
        super().__init__()
        assert assign in ('perscale', 'joint', 'size')
        self.assign = assign
        self.k, self.size_t, self.img, self.obj_iou = k, size_t, img, obj_iou
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls
        self.bce = nn.BCEWithLogitsLoss()

    def forward_joint(self, preds, targets):
        """One Hungarian matching over the union of all scales: every GT gets exactly one
        positive in total (not one per scale), so scales compete instead of duplicating."""
        device = preds[0].device
        B = preds[0].shape[0]
        sizes = [p.shape[1] for p in preds]
        offs = [0]
        for n in sizes:
            offs.append(offs[-1] + n)
        obj_t = [torch.zeros(B, n, device=device) for n in sizes]
        box_t = [torch.zeros(B, n, 4, device=device) for n in sizes]
        mask = [torch.zeros(B, n, device=device, dtype=torch.bool) for n in sizes]
        dec = [[None] * B for _ in preds]
        for b in range(B):
            cxs, xys, cfs = [], [], []
            for s_i, p in enumerate(preds):
                H = W = int(p.shape[1] ** 0.5)
                c, xy, cf = decode_scale(p[b], H, W, device)
                dec[s_i][b] = c
                cxs.append(c); xys.append(xy); cfs.append(cf)
            gt = targets[b][-1].to(device)
            if gt.shape[0] == 0:
                continue
            gt_c = gt[:, 1:5]
            gt_xy = box_cxcywh_to_xyxy(gt_c).clamp(0, 1)
            pi, gi = hungarian_match(torch.cat(cxs), torch.cat(xys), torch.cat(cfs).detach(),
                                     gt_c, gt_xy)
            pi, gi = pi.to(device), gi.to(device)
            for s_i in range(len(preds)):
                sel = (pi >= offs[s_i]) & (pi < offs[s_i + 1])
                if sel.any():
                    li = pi[sel] - offs[s_i]
                    obj_t[s_i][b, li] = 1.0
                    mask[s_i][b, li] = True
                    box_t[s_i][b, li] = gt_c[gi[sel]]
        cls_loss = torch.tensor(0.0, device=device)
        pxy, gxy = [], []
        for s_i, p in enumerate(preds):
            cls_loss = cls_loss + self.bce(p[..., 4], obj_t[s_i])
            if mask[s_i].any():
                d = torch.stack(dec[s_i])
                pxy.append(box_cxcywh_to_xyxy(d[mask[s_i]]).clamp(0, 1))
                gxy.append(box_cxcywh_to_xyxy(box_t[s_i][mask[s_i]]).clamp(0, 1))
        box_loss = torch.tensor(0.0, device=device)
        if pxy:
            giou = torchvision.ops.generalized_box_iou(torch.cat(pxy), torch.cat(gxy)).diagonal()
            box_loss = (1 - giou).mean() * len(preds)   # same magnitude as the per-scale sum
        loss = self.lambda_cls * cls_loss + self.lambda_box * box_loss
        return loss, box_loss.detach(), cls_loss.detach()

    def forward(self, preds, targets):
        if self.assign == 'joint':
            return self.forward_joint(preds, targets)
        total_cls_loss = torch.tensor(0.0, device=preds[0].device)
        total_box_loss = torch.tensor(0.0, device=preds[0].device)
        for s_i, scale_pred in enumerate(preds):
            B, HW, _ = scale_pred.shape
            device = scale_pred.device
            H = W = int(HW ** 0.5)
            obj_target = torch.zeros(B, HW, device=device)
            box_target = torch.zeros(B, HW, 4, device=device)
            box_mask = torch.zeros(B, HW, device=device, dtype=torch.bool)

            # FIX: boxes are decoded exactly as at inference/matching (cell offset + grid),
            # so the GIoU loss supervises the same boxes that are evaluated.
            dec_list = []
            for b in range(B):
                pred_cxcywh, pred_xyxy, pred_conf = decode_scale(scale_pred[b], H, W, device)
                dec_list.append(pred_cxcywh)
                gt = targets[b][-1].to(device)
                if self.assign == 'size' and gt.shape[0]:
                    # each GT goes to ONE scale by its size (P3 small .. P5 large), k positives per GT
                    sz = (gt[:, 3] * gt[:, 4]).sqrt() * self.img
                    gt = gt[((sz >= self.size_t[0]).long() + (sz >= self.size_t[1]).long()) == s_i]
                    if self.k > 1 and gt.shape[0]:
                        gt = gt.repeat(self.k, 1)
                if gt.shape[0] == 0:
                    continue
                gt_cxcywh = gt[:, 1:5]
                gt_xyxy = box_cxcywh_to_xyxy(gt_cxcywh).clamp(0, 1)
                pred_idx, gt_idx = hungarian_match(pred_cxcywh, pred_xyxy, pred_conf.detach(),
                                                   gt_cxcywh, gt_xyxy)
                if pred_idx.numel() == 0:
                    continue
                if self.obj_iou:
                    # quality-aware objectness: target = IoU of the matched box (detached), so
                    # confidence ranks well-localised boxes higher (helps AP@0.75)
                    with torch.no_grad():
                        q = torchvision.ops.box_iou(pred_xyxy[pred_idx], gt_xyxy[gt_idx]).diagonal()
                    obj_target[b, pred_idx] = q.clamp(min=0.05, max=1.0).to(obj_target.dtype)
                else:
                    obj_target[b, pred_idx] = 1.0
                box_mask[b, pred_idx] = True
                box_target[b, pred_idx] = gt_cxcywh[gt_idx]
            dec = torch.stack(dec_list)                      # [B, HW, 4], differentiable

            total_cls_loss = total_cls_loss + self.bce(scale_pred[..., 4], obj_target)
            if box_mask.any():
                pxy = box_cxcywh_to_xyxy(dec[box_mask]).clamp(0, 1)
                gxy = box_cxcywh_to_xyxy(box_target[box_mask]).clamp(0, 1)
                giou = torchvision.ops.generalized_box_iou(pxy, gxy).diagonal()
                total_box_loss = total_box_loss + (1 - giou).mean()
        loss = self.lambda_cls * total_cls_loss + self.lambda_box * total_box_loss
        return loss, total_box_loss.detach(), total_cls_loss.detach()


def make_ds(seqs, T, img_size):
    return MOT17ClipDataset(root='data/mot17', split='train', T=T, img_size=img_size,
                            detector='DPM', stride=4, seq_names=seqs)


def metrics(model, ds, device, img_size):
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    a50, p50, r50, f50, n = evaluate(model, loader, device, img_size,
                                     iou_thresh=0.5, conf_thresh=0.01, nms_iou=0.5)
    a75, p75, r75, f75, _ = evaluate(model, loader, device, img_size,
                                     iou_thresh=0.75, conf_thresh=0.01, nms_iou=0.5)
    return {'n_gt': n, 'AP50': a50 * 100, 'P50': p50 * 100, 'R50': r50 * 100, 'F1_50': f50 * 100,
            'AP75': a75 * 100, 'F1_75': f75 * 100, 'mAP': (a50 + a75) * 50}


def train(a):
    torch.manual_seed(a.seed)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    MAX_T, IMG_SIZE, BATCH_SIZE = 8, 640, 4
    SAVE_DIR = 'checkpoints'
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)
    tag = a.tag or f'clean_T{a.T}_{a.mode}_s{a.seed}'

    seq_root = os.path.join('data/mot17', 'train')
    all_seq = sorted(s for s in os.listdir(seq_root) if s.endswith('DPM'))
    assert a.val != a.test, 'val and test must differ'
    train_seq = [s for s in all_seq if s not in (a.val, a.test)]
    print(f'[{tag}] mode={a.mode} T={a.T} seed={a.seed}')
    print(f'train: {train_seq}\nval (epoch selection): {a.val}\ntest (report only): {a.test}')

    train_ds = make_ds(train_seq, a.T, IMG_SIZE)
    val_ds = make_ds([a.val], a.T, IMG_SIZE)
    test_ds = make_ds([a.test], a.T, IMG_SIZE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    print(f'clips: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}')

    a.tam_levels = ','.join(str(l) for l in sorted({int(x) for x in a.tam_levels.split(',')}))
    model = HSTANet(num_classes=1, model_size='n', max_T=MAX_T, temporal_mode=a.mode,
                    tam_levels=tuple(int(x) for x in a.tam_levels.split(','))).to(DEVICE)

    if a.init == 'coco':
        print('init: pretrained backbone only (heads/neck/temporal modules random)')
    else:
        ck = torch.load(a.init, map_location=DEVICE)
        seen = set(ck.get('train_seqs', [])) & {a.val, a.test}
        if 'train_seqs' not in ck and not a.allow_unknown_init:
            raise SystemExit('init checkpoint has no train_seqs record: cannot prove it did not see '
                             'val/test. Use a checkpoint made by train_clean.py or --allow_unknown_init.')
        if seen:
            raise SystemExit(f'LEAK: init checkpoint was trained on {sorted(seen)}')
        load_with_pe_expand(model, ck['model_state'], strict=False)

    bb = list(model.backbone.backbone.parameters())
    temporal = [p for n, p in model.named_parameters() if n.startswith(('tam_p', 'tam2_p'))]
    skip = {id(p) for p in bb} | {id(p) for p in temporal}
    rest = [p for p in model.parameters() if id(p) not in skip]
    groups = [{'params': bb, 'lr': a.lr}, {'params': rest, 'lr': a.lr_head}]
    if temporal:
        groups.append({'params': temporal, 'lr': a.lr_tam})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.cos_T)
    criterion = HSTANetLoss(assign=a.assign, k=a.k, size_t=tuple(float(x) for x in a.size_t.split(',')), obj_iou=a.obj_iou)

    def set_bb(flag):
        for p in bb:
            p.requires_grad = flag
    set_bb(a.freeze_epochs == 0)

    best_score, no_imp = -1.0, 0
    ckpt_path = os.path.join(SAVE_DIR, f'{tag}.pt')
    hist = []
    for epoch in range(a.epochs):
        if epoch == a.freeze_epochs and a.freeze_epochs > 0:
            set_bb(True)
            print('backbone unfrozen')
        model.train()
        if epoch < a.freeze_epochs:
            model.backbone.backbone.eval()
        t0, tr = time.time(), 0.0
        for i, (clips, targets) in enumerate(train_loader):
            clips = clips.to(DEVICE)
            optimizer.zero_grad()
            loss, bl, cl = criterion(model(clips), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            tr += loss.item()
        scheduler.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for clips, targets in val_loader:
                vl += criterion(model(clips.to(DEVICE)), targets)[0].item()
        tr /= len(train_loader); vl /= len(val_loader)
        a50, _, _, f50, _ = evaluate(model, DataLoader(val_ds, batch_size=1, shuffle=False,
                                     collate_fn=collate_fn, num_workers=0), DEVICE, IMG_SIZE,
                                     iou_thresh=0.5, conf_thresh=0.01, nms_iou=0.5)
        a75 = evaluate(model, DataLoader(val_ds, batch_size=1, shuffle=False,
                       collate_fn=collate_fn, num_workers=0), DEVICE, IMG_SIZE,
                       iou_thresh=0.75, conf_thresh=0.01, nms_iou=0.5)[0]
        score = (a50 + a75) / 2
        print(f'Epoch [{epoch+1}/{a.epochs}] train={tr:.4f} val={vl:.4f} time={time.time()-t0:.0f}s '
              f'AP50={a50:.3f} AP75={a75:.3f} F1={f50:.3f} score={score:.4f}')
        if a.mode == 'tam2':
            print('  gate:', {f'P{l + 3}': round(getattr(model, f'tam2_p{l + 3}').gate.abs().mean().item(), 4)
                              for l in model.tam_levels})
        hist.append((epoch + 1, tr, vl, a50, a75, score))
        if score > best_score:
            best_score, no_imp = score, 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'score': score,
                        'T': a.T, 'max_T': MAX_T, 'seed': a.seed, 'temporal_mode': a.mode, 'tam_levels': list(model.tam_levels),
                        'train_seqs': train_seq, 'val_seqs': [a.val], 'test_seqs': [a.test]},
                       ckpt_path)
            print(f'  -> saved best ({score:.4f})')
        else:
            no_imp += 1
            if no_imp >= a.patience:
                print(f'early stop at epoch {epoch+1}')
                break

    with open(os.path.join('results', f'{tag}_history.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'val_loss', 'val_AP50', 'val_AP75', 'val_score'])
        w.writerows(hist)

    best = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(best['model_state']); model.eval()
    res = {'tag': tag, 'mode': a.mode, 'tam_levels': a.tam_levels, 'T': a.T, 'seed': a.seed, 'best_epoch': best['epoch'] + 1,
           'val_seq': a.val, 'test_seq': a.test, 'init': a.init,
           'val': metrics(model, val_ds, DEVICE, IMG_SIZE),
           'test': metrics(model, test_ds, DEVICE, IMG_SIZE)}
    with open(os.path.join('results', f'{tag}.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"FINAL {tag}: val mAP={res['val']['mAP']:.2f}  TEST mAP={res['test']['mAP']:.2f} "
          f"(AP50 {res['test']['AP50']:.2f}, AP75 {res['test']['AP75']:.2f}, F1 {res['test']['F1_50']:.2f})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--T', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mode', default='tam', choices=['tam', 'last', 'mean', 'tam2'])
    p.add_argument('--val', default='MOT17-09-DPM')
    p.add_argument('--test', default='MOT17-11-DPM')
    p.add_argument('--init', default='coco', help="'coco' or path to a train_clean.py checkpoint")
    p.add_argument('--allow_unknown_init', action='store_true')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--cos_T', type=int, default=20)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--freeze_epochs', type=int, default=0)
    p.add_argument('--lr', type=float, default=2e-6, help='backbone')
    p.add_argument('--lr_head', type=float, default=2e-5, help='neck + detection heads')
    p.add_argument('--lr_tam', type=float, default=5e-4, help='temporal modules (tam and tam2)')
    p.add_argument('--assign', default='perscale', choices=['perscale', 'joint', 'size'])
    p.add_argument('--k', type=int, default=1, help="positives per GT for --assign size")
    p.add_argument('--size_t', default='32,64', help='sqrt(w*h) px thresholds P3|P4|P5 for --assign size')
    p.add_argument('--obj_iou', action='store_true', help='IoU-aware objectness target (perscale/size)')
    p.add_argument('--tam_levels', default='0,1,2', help='FPN levels with the tam2 temporal module: 0=P3,1=P4,2=P5 (comma list)')
    p.add_argument('--tag', default='')
    train(p.parse_args())
