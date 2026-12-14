import torch
import torchvision
from scipy.optimize import linear_sum_assignment

import numpy as np
from scipy.optimize import linear_sum_assignment
import torchvision


def box_cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def decode_scale(scale_pred, H, W, device):
    """scale_pred: [HW, 5+num_classes] raw. Возвращает cxcywh, xyxy, conf — всё normalized [0,1]."""
    gy, gx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    gx, gy = gx.flatten().float(), gy.flatten().float()

    cx = (torch.sigmoid(scale_pred[:, 0]) + gx) / W
    cy = (torch.sigmoid(scale_pred[:, 1]) + gy) / H
    w  = torch.sigmoid(scale_pred[:, 2])
    h  = torch.sigmoid(scale_pred[:, 3])
    conf = torch.sigmoid(scale_pred[:, 4])

    cxcywh = torch.stack([cx, cy, w, h], dim=-1)
    xyxy = box_cxcywh_to_xyxy(cxcywh).clamp(0, 1)
    return cxcywh, xyxy, conf


def hungarian_match(pred_cxcywh, pred_xyxy, pred_conf, gt_cxcywh, gt_xyxy,
                     w_cls=1.0, w_l1=5.0, w_giou=2.0):
    """Возвращает (matched_pred_idx, matched_gt_idx) для одного (batch_item, scale)."""
    n_gt = gt_cxcywh.shape[0]
    if n_gt == 0:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty

    cls_cost  = -pred_conf.unsqueeze(1).expand(-1, n_gt)                      # [N_pred, N_gt]
    l1_cost   = torch.cdist(pred_cxcywh, gt_cxcywh, p=1)                      # [N_pred, N_gt]
    giou_cost = 1 - torchvision.ops.generalized_box_iou(pred_xyxy, gt_xyxy)   # [N_pred, N_gt]

    cost = (w_cls * cls_cost + w_l1 * l1_cost + w_giou * giou_cost).detach().cpu().numpy()
    pred_idx, gt_idx = linear_sum_assignment(cost)
    return torch.as_tensor(pred_idx, dtype=torch.long), torch.as_tensor(gt_idx, dtype=torch.long)