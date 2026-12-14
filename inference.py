import torch
import cv2
import numpy as np
from models.hstanet import HSTANet
import torchvision

def load_model(checkpoint_path, device):
    model = HSTANet(num_classes=1, model_size='n').to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f'Loaded checkpoint (epoch {ckpt["epoch"]+1}, val_loss={ckpt["val_loss"]:.4f})')
    return model

def preprocess_clip(frame_paths, img_size=640, device='cuda'):
    frames = []
    orig_shapes = []
    for path in frame_paths:
        img = cv2.imread(path)
        orig_shapes.append(img.shape[:2])  # (h, w)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        frames.append(img)
    clip = torch.stack(frames).unsqueeze(0).to(device)  # [1, T, 3, H, W]
    return clip, orig_shapes

def apply_nms(boxes_all, iou_thresh=0.4):
    """Применяем NMS для удаления дублирующихся боксов"""
    if not boxes_all:
        return []
    
    boxes_tensor = torch.tensor([[x1, y1, x2, y2] for x1, y1, x2, y2, _ in boxes_all], dtype=torch.float32)
    scores_tensor = torch.tensor([conf for _, _, _, _, conf in boxes_all], dtype=torch.float32)
    
    keep = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_thresh)
    return [boxes_all[i] for i in keep]

def decode_predictions(preds, orig_h, orig_w, conf_thresh=0.5):
    """Декодируем предсказания в bbox"""
    boxes_all = []
    strides = [8, 16, 32]  # P3, P4, P5

    for scale_idx, pred in enumerate(preds):
        # pred: [1, HW, 85] -> берём batch=0
        p = pred[0]  # [HW, 85]
        HW = p.shape[0]
        H = W = int(HW ** 0.5)
        stride = strides[scale_idx]

        # Confidence score
        conf = torch.sigmoid(p[:, 4])  # [HW]
        mask = conf > conf_thresh

        if mask.sum() == 0:
            continue

        # Grid координаты
        gy, gx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        gx = gx.flatten().float().to(pred.device)
        gy = gy.flatten().float().to(pred.device)

        # Decode cx, cy, w, h
        cx = (torch.sigmoid(p[:, 0]) + gx) / W
        cy = (torch.sigmoid(p[:, 1]) + gy) / H
        w  = torch.sigmoid(p[:, 2])
        h  = torch.sigmoid(p[:, 3])

        # Конвертируем в пиксели оригинального изображения
        cx_px = cx[mask] * orig_w
        cy_px = cy[mask] * orig_h
        w_px  = w[mask]  * orig_w
        h_px  = h[mask]  * orig_h

        for i in range(mask.sum()):
            x1 = int(cx_px[i] - w_px[i] / 2)
            y1 = int(cy_px[i] - h_px[i] / 2)
            x2 = int(cx_px[i] + w_px[i] / 2)
            y2 = int(cy_px[i] + h_px[i] / 2)
            boxes_all.append((x1, y1, x2, y2, conf[mask][i].item()))

    return boxes_all

def run_on_sequence(seq_path, model, device, T=4, conf_thresh=0.3):
    """Запуск на одной MOT17 последовательности"""
    import os
    img_dir = os.path.join(seq_path, 'img1')
    frames = sorted(os.listdir(img_dir))

    out_dir = 'output'
    os.makedirs(out_dir, exist_ok=True)

    for start in range(0, len(frames) - T + 1, T):
        paths = [os.path.join(img_dir, frames[start + t]) for t in range(T)]
        clip, orig_shapes = preprocess_clip(paths, device=device)
        orig_h, orig_w = orig_shapes[-1]

        with torch.no_grad():
            preds = model(clip)

        boxes = decode_predictions(preds, orig_h, orig_w, conf_thresh=0.45)
        boxes = apply_nms(boxes, iou_thresh=0.25)

        # Визуализируем последний кадр clip'а
        img = cv2.imread(paths[-1])
        for (x1, y1, x2, y2, conf) in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{conf:.2f}', (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        out_path = os.path.join(out_dir, f'frame_{start+T:04d}.jpg')
        cv2.imwrite(out_path, img)

    print(f'Saved {len(frames)//T} frames to {out_dir}/')


if __name__ == '__main__':
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_model('checkpoints/best.pt', DEVICE)

    # Запускаем на MOT17-02
    run_on_sequence(
        seq_path='data/mot17/train/MOT17-02-DPM',
        model=model,
        device=DEVICE,
        T=4,
        conf_thresh=0.3
    )