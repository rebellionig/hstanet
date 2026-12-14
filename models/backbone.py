import torch
import torch.nn as nn
from ultralytics import YOLO

class YOLOv8Backbone(nn.Module):
    """
    YOLOv8 backbone + FPN neck, возвращает multi-scale features.
    Обрабатывает каждый кадр независимо (shared weights).
    Output: dict с ключами 'P3', 'P4', 'P5'
    """
    def __init__(self, model_size='n'):
        super().__init__()
        # Загружаем YOLOv8 и извлекаем backbone + neck
        yolo = YOLO(f'yolov8{model_size}.pt')
        self.model = yolo.model.model  # nn.Sequential слои
        
        # YOLOv8n: слои 0-9 backbone, 10-22 neck+head
        # Нам нужны только backbone (0-9) и neck (10-18)
        self.backbone = self.model[:10]
        self.neck = self.model[10:19]
        
        # Замораживаем backbone для начала (fine-tune позже)
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward_single(self, x):
        """Один кадр через backbone + neck"""
        features = []
        out = x
        for i, layer in enumerate(self.backbone):
            out = layer(out)
            if i in [4, 6, 9]:  # P3, P4, P5 уровни
                features.append(out)
        return features  # [P3, P4, P5]

    def forward(self, x):
        """
        x: [B, T, 3, H, W]
        returns: dict of [B, T, C, h, w] per FPN level
        """
        B, T, C, H, W = x.shape
        
        p3_list, p4_list, p5_list = [], [], []
        
        for t in range(T):
            frame = x[:, t]  # [B, 3, H, W]
            feats = self.forward_single(frame)
            p3_list.append(feats[0])
            p4_list.append(feats[1])
            p5_list.append(feats[2])
        
        return {
            'P3': torch.stack(p3_list, dim=1),  # [B, T, C, h, w]
            'P4': torch.stack(p4_list, dim=1),
            'P5': torch.stack(p5_list, dim=1),
        }


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = YOLOv8Backbone(model_size='n').to(device)
    
    # Тест: batch=2, T=4, 640x640
    x = torch.randn(2, 4, 3, 640, 640).to(device)
    
    with torch.no_grad():
        feats = model(x)
    
    for level, feat in feats.items():
        print(f'{level}: {feat.shape}')
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'Params: {trainable:,} trainable / {total:,} total')
    print('OK')