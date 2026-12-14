import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import time
import torch.nn.functional as F
import torchvision
from models.hstanet import HSTANet
from data.dataset import MOT17ClipDataset, collate_fn
from models.matcher import box_cxcywh_to_xyxy, decode_scale, hungarian_match
import argparse
from models.hstanet import HSTANet, load_with_pe_expand
from evaluate import evaluate

# ─── Loss ────────────────────────────────────────────────────────────────────

class HSTANetLoss(nn.Module):
    def __init__(self, lambda_box=5.0, lambda_cls=1.0):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, preds, targets):
        total_cls_loss = torch.tensor(0.0, device=preds[0].device)
        total_box_loss = torch.tensor(0.0, device=preds[0].device)

        for scale_pred in preds:
            B, HW, _ = scale_pred.shape
            device = scale_pred.device
            H = W = int(HW ** 0.5)

            obj_target = torch.zeros(B, HW, device=device)
            box_target = torch.zeros(B, HW, 4, device=device)
            box_mask   = torch.zeros(B, HW, device=device, dtype=torch.bool)

            for b in range(B):
                gt = targets[b][-1].to(device)
                if gt.shape[0] == 0:
                    continue

                gt_cxcywh = gt[:, 1:5]
                gt_xyxy = box_cxcywh_to_xyxy(gt_cxcywh).clamp(0, 1)

                pred_cxcywh, pred_xyxy, pred_conf = decode_scale(scale_pred[b], H, W, device)

                pred_idx, gt_idx = hungarian_match(
                    pred_cxcywh, pred_xyxy, pred_conf.detach(),
                    gt_cxcywh, gt_xyxy
                )
                if pred_idx.numel() == 0:
                    continue

                obj_target[b, pred_idx] = 1.0
                box_mask[b, pred_idx] = True
                box_target[b, pred_idx] = gt_cxcywh[gt_idx]

            conf_pred = scale_pred[..., 4]
            total_cls_loss = total_cls_loss + self.bce(conf_pred, obj_target)

            if box_mask.any():
                pred_boxes_cxcywh = torch.sigmoid(scale_pred[..., :4])
                pred_xyxy_matched = box_cxcywh_to_xyxy(pred_boxes_cxcywh[box_mask]).clamp(0, 1)
                gt_xyxy_matched   = box_cxcywh_to_xyxy(box_target[box_mask]).clamp(0, 1)

                giou = torchvision.ops.generalized_box_iou(
                    pred_xyxy_matched, gt_xyxy_matched
                ).diagonal()  # попарный GIoU, не полная матрица
                box_loss = (1 - giou).mean()
                total_box_loss = total_box_loss + box_loss

        loss = self.lambda_cls * total_cls_loss + self.lambda_box * total_box_loss
        return loss, total_box_loss.detach(), total_cls_loss.detach()


# ─── Train ───────────────────────────────────────────────────────────────────

def train(T, seed=0, mode='tam'):
    torch.manual_seed(seed)
    # Config
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    EPOCHS = 60
    BATCH_SIZE = 4
    LR = 2e-6
    MAX_T = 8
    IMG_SIZE = 640
    SAVE_DIR = 'checkpoints'
    PATIENCE = 10
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f'Device: {DEVICE}')
    print(f'Batch size: {BATCH_SIZE}, T={T}, img_size={IMG_SIZE}')

    # Список всех последовательностей (например, 7 штук с суффиксом DPM)
    seq_root = os.path.join('data/mot17', 'train')
    all_seq_names = sorted([s for s in os.listdir(seq_root) if s.endswith('DPM')])

    val_seq_names   = ['MOT17-09-DPM']
    train_seq_names = [s for s in all_seq_names if s not in val_seq_names]

    print(f'Train sequences: {train_seq_names}')
    print(f'Val sequences:   {val_seq_names}')

    train_ds = MOT17ClipDataset(
        root='data/mot17', split='train', T=T, img_size=IMG_SIZE,
        detector='DPM', stride=4, seq_names=train_seq_names
    )
    val_ds = MOT17ClipDataset(
        root='data/mot17', split='train', T=T, img_size=IMG_SIZE,
        detector='DPM', stride=4, seq_names=val_seq_names
   )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    eval_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                         collate_fn=collate_fn, num_workers=0)

    print(f'Train: {len(train_ds)} clips, Val: {len(val_ds)} clips')

    # Model
    # Загружаем предыдущий checkpoint и размораживаем backbone
    model = HSTANet(num_classes=1, model_size='n', max_T=MAX_T, temporal_mode=mode).to(DEVICE)
    ckpt = torch.load('checkpoints/v04_T4.pt', map_location=DEVICE)
    load_with_pe_expand(model, ckpt['model_state'], strict=(mode != 'tam2'))
    

    # Размораживаем backbone
    for param in model.backbone.backbone.parameters():
        param.requires_grad = True

    print('Backbone unfrozen')  # 1 класс: person
    groups = [
        {'params': model.backbone.backbone.parameters(), 'lr': LR},
        {'params': list(model.backbone.neck.parameters()) +
                   list(model.tam_p3.parameters()) +
                   list(model.tam_p4.parameters()) +
                   list(model.tam_p5.parameters()) +
                   list(model.head_p3.parameters()) +
                   list(model.head_p4.parameters()) +
                   list(model.head_p5.parameters()), 'lr': LR * 10},
    ]
    if mode == 'tam2':
        tam2_params = (list(model.tam2_p3.parameters()) + list(model.tam2_p4.parameters())
                       + list(model.tam2_p5.parameters()))
        groups.append({'params': tam2_params, 'lr': 5e-4})

    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    criterion = HSTANetLoss()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params: {trainable:,}')

    best_score = -1.0
    epochs_no_improve = 0
    
    history = {'epoch': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(EPOCHS):
        # ── Train ──
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for i, (clips, targets) in enumerate(train_loader):
            clips = clips.to(DEVICE)

            optimizer.zero_grad()
            preds = model(clips)
            loss, box_l, cls_l = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            train_loss += loss.item()

            if i % 50 == 0:
                print(f'  [{i}/{len(train_loader)}] loss={loss.item():.4f} '
                      f'box={box_l.item():.4f} cls={cls_l.item():.4f}')

        scheduler.step()

        # ── Val ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for clips, targets in val_loader:
                clips = clips.to(DEVICE)
                preds = model(clips)
                loss, _, _ = criterion(preds, targets)
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)
        elapsed = time.time() - t0

        print(f'Epoch [{epoch+1}/{EPOCHS}] '
              f'train={train_loss:.4f} val={val_loss:.4f} '
              f'lr={scheduler.get_last_lr()[0]:.6f} '
              f'time={elapsed:.1f}s')
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # Сохраняем лучшую модель
                # Сохраняем лучшую модель (по AP на валидации)
        ap50, p50, r50, f50, _ = evaluate(model, eval_loader, DEVICE, IMG_SIZE,
                                          iou_thresh=0.5, conf_thresh=0.01, nms_iou=0.5)
        ap75, _, _, _, _ = evaluate(model, eval_loader, DEVICE, IMG_SIZE,
                                    iou_thresh=0.75, conf_thresh=0.01, nms_iou=0.5)
        score = (ap50 + ap75) / 2
        print(f'  AP@0.5={ap50:.3f} AP@0.75={ap75:.3f} F1={f50:.3f} score={score:.3f}')

        if score > best_score:
            best_score = score
            epochs_no_improve = 0
            
            name = (f'ablation_T{T}_s{seed}.pt' if mode == 'tam'
                    else f'ablation_T{T}_{mode}_s{seed}.pt')
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_loss': val_loss,
                'score': score,
                'ap50': ap50, 'ap75': ap75,
                'T': T, 'max_T': MAX_T, 'seed': seed,
                'temporal_mode': mode,
            }, os.path.join(SAVE_DIR, name))

            
            print(f'  → Saved best model (score={score:.4f})')
        else:
            epochs_no_improve += 1
            print(f'  No improvement for {epochs_no_improve}/{PATIENCE} epochs')

        if epochs_no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch+1}')
            break

    print('Training complete.')
    print(f'Best score: {best_score:.4f}')


    import csv
    with open(os.path.join(SAVE_DIR, 'history.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss'])
        for e, tl, vl in zip(history['epoch'], history['train_loss'], history['val_loss']):
            writer.writerow([e, tl, vl])

    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    plt.plot(history['epoch'], history['train_loss'], label='Train Loss')
    plt.plot(history['epoch'], history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('HSTANet v0.4 Training Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(SAVE_DIR, 'loss_curve.png'), dpi=150)
    print(f'Saved training curve to {SAVE_DIR}/loss_curve.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--T', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', default='tam', choices=['tam', 'last', 'mean', 'tam2'])
    args = parser.parse_args()
    train(args.T, args.seed, args.mode)