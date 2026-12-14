import torch
import torchvision
from torch.utils.data import DataLoader
from models.hstanet import HSTANet
from data.dataset import MOT17ClipDataset, collate_fn
import os
import argparse

def compute_iou(box1, box2):
    """box: [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def decode_predictions(preds, img_size=640, conf_thresh=0.01, nms_iou=0.5):
    """Декодируем предсказания -> [x1,y1,x2,y2,conf] в пикселях img_size"""
    boxes_all = []
    scores_all = []

    for scale_pred in preds:
        B, HW, _ = scale_pred.shape
        H = W = int(HW ** 0.5)
        device = scale_pred.device

        gy, gx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        gx = gx.flatten().float().to(device)
        gy = gy.flatten().float().to(device)

        # Берём batch=0
        p = scale_pred[0]
        conf = torch.sigmoid(p[:, 4])
        mask = conf > conf_thresh

        if mask.sum() == 0:
            continue

        cx = (torch.sigmoid(p[:, 0]) + gx) / W
        cy = (torch.sigmoid(p[:, 1]) + gy) / H
        w  = torch.sigmoid(p[:, 2])
        h  = torch.sigmoid(p[:, 3])

        cx = cx[mask] * img_size
        cy = cy[mask] * img_size
        w  = w[mask]  * img_size
        h  = h[mask]  * img_size

        x1 = (cx - w / 2).clamp(0, img_size)
        y1 = (cy - h / 2).clamp(0, img_size)
        x2 = (cx + w / 2).clamp(0, img_size)
        y2 = (cy + h / 2).clamp(0, img_size)

        boxes = torch.stack([x1, y1, x2, y2], dim=1)
        boxes_all.append(boxes)
        scores_all.append(conf[mask])

    if not boxes_all:
        return torch.zeros(0, 4), torch.zeros(0)

    boxes_all  = torch.cat(boxes_all,  dim=0)
    scores_all = torch.cat(scores_all, dim=0)

    # NMS
    keep = torchvision.ops.nms(boxes_all, scores_all, iou_threshold=nms_iou)
    return boxes_all[keep], scores_all[keep]


def compute_ap(recalls, precisions):
    """AP по 11-точечной интерполяции"""
    ap = 0.0
    for thr in [i / 10 for i in range(11)]:
        prec_at_rec = [p for r, p in zip(recalls, precisions) if r >= thr]
        ap += max(prec_at_rec) if prec_at_rec else 0.0
    return ap / 11


def evaluate(model, loader, device, img_size=640, iou_thresh=0.5,
             conf_thresh=0.01, nms_iou=0.5):
    model.eval()

    all_detections = []  # список (conf, tp) для каждого detection
    total_gt = 0

    with torch.no_grad():
        for clips, targets in loader:
            # batch_size=1 для простоты
            clip = clips[0:1].to(device)
            gt = targets[0][-1].to(device)  # GT последнего кадра

            # GT боксы в пикселях
            if gt.shape[0] == 0:
                continue

            gt_cx = gt[:, 1] * img_size
            gt_cy = gt[:, 2] * img_size
            gt_w  = gt[:, 3] * img_size
            gt_h  = gt[:, 4] * img_size
            gt_boxes = torch.stack([
                gt_cx - gt_w / 2,
                gt_cy - gt_h / 2,
                gt_cx + gt_w / 2,
                gt_cy + gt_h / 2
            ], dim=1)

            total_gt += gt_boxes.shape[0]

            # Предсказания
            preds = model(clip)
            pred_boxes, pred_scores = decode_predictions(preds, img_size, conf_thresh, nms_iou)

            if pred_boxes.shape[0] == 0:
                continue

            # Сортируем по confidence (убывание)
            order = pred_scores.argsort(descending=True)
            pred_boxes  = pred_boxes[order]
            pred_scores = pred_scores[order]

            matched_gt = set()

            for i in range(pred_boxes.shape[0]):
                pb = pred_boxes[i].cpu().tolist()
                best_iou = 0.0
                best_j   = -1

                for j in range(gt_boxes.shape[0]):
                    if j in matched_gt:
                        continue
                    iou = compute_iou(pb, gt_boxes[j].cpu().tolist())
                    if iou > best_iou:
                        best_iou = iou
                        best_j   = j

                if best_iou >= iou_thresh and best_j not in matched_gt:
                    matched_gt.add(best_j)
                    all_detections.append((pred_scores[i].item(), 1))  # TP
                else:
                    all_detections.append((pred_scores[i].item(), 0))  # FP

    if not all_detections or total_gt == 0:
        print('No detections or GT found')
        return 0.0, 0.0, 0.0, 0.0, total_gt

    # Сортируем все детекции по confidence
    all_detections.sort(key=lambda x: -x[0])

    tp_cum = 0
    fp_cum = 0
    recalls    = []
    precisions = []

    for conf, tp in all_detections:
        if tp:
            tp_cum += 1
        else:
            fp_cum += 1

        recall    = tp_cum / total_gt
        precision = tp_cum / (tp_cum + fp_cum)
        recalls.append(recall)
        precisions.append(precision)

    ap = compute_ap(recalls, precisions)

    # F1 при conf=0.5
    tp_50 = sum(1 for c, t in all_detections if t == 1 and c >= 0.5)
    fp_50 = sum(1 for c, t in all_detections if t == 0 and c >= 0.5)
    fn_50 = total_gt - tp_50

    precision_50 = tp_50 / (tp_50 + fp_50 + 1e-6)
    recall_50    = tp_50 / (tp_50 + fn_50 + 1e-6)
    f1_50        = 2 * precision_50 * recall_50 / (precision_50 + recall_50 + 1e-6)

    return ap, precision_50, recall_50, f1_50, total_gt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='checkpoints/best.pt')
    parser.add_argument('--T', type=int, default=4)
    parser.add_argument('--conf', type=float, default=0.01)
    parser.add_argument('--nms', type=float, default=0.5)
    args = parser.parse_args()

    DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
    IMG_SIZE = 640

    ckpt  = torch.load(args.ckpt, map_location=DEVICE)
    model = HSTANet(num_classes=1, model_size='n', max_T=ckpt.get('max_T', 4), temporal_mode=ckpt.get('temporal_mode', 'tam')).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    print(f'Loaded {args.ckpt}: epoch {ckpt["epoch"]+1}, val_loss={ckpt["val_loss"]:.4f}, '
      f'T={args.T}, mode={ckpt.get("temporal_mode", "tam")}')

    val_seq_names = ['MOT17-09-DPM']
    val_ds = MOT17ClipDataset(
        root='data/mot17', split='train', T=args.T, img_size=IMG_SIZE,
        detector='DPM', stride=4, seq_names=val_seq_names
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

    print(f'Evaluating on {len(val_ds)} clips...')

    # IoU=0.5
    ap50, prec, rec, f1, n_gt = evaluate(model, val_loader, DEVICE, IMG_SIZE,
                                     iou_thresh=0.5,
                                     conf_thresh=args.conf, nms_iou=args.nms)
    print(f'\n── Results (IoU=0.5) ──────────────────')
    print(f'Total GT boxes : {n_gt}')
    print(f'AP@0.5         : {ap50:.4f}  ({ap50*100:.1f}%)')
    print(f'Precision@0.5  : {prec:.4f}  ({prec*100:.1f}%)')
    print(f'Recall@0.5     : {rec:.4f}  ({rec*100:.1f}%)')
    print(f'F1@0.5         : {f1:.4f}  ({f1*100:.1f}%)')

    # IoU=0.75
    ap75, prec75, rec75, f175, _ = evaluate(model, val_loader, DEVICE, IMG_SIZE,
                                        iou_thresh=0.75,
                                        conf_thresh=args.conf, nms_iou=args.nms)
    print(f'\n── Results (IoU=0.75) ─────────────────')
    print(f'AP@0.75        : {ap75:.4f}  ({ap75*100:.1f}%)')
    print(f'Precision@0.75 : {prec75:.4f}  ({prec75*100:.1f}%)')
    print(f'Recall@0.75    : {rec75:.4f}  ({rec75*100:.1f}%)')
    print(f'F1@0.75        : {f175:.4f}  ({f175*100:.1f}%)')

    print(f'\nmAP@[0.5:0.75] : {(ap50+ap75)/2:.4f}  ({(ap50+ap75)/2*100:.1f}%)')