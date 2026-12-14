from email.policy import strict

import torch
import torch.nn as nn
from .backbone import YOLOv8Backbone
from .temporal import TemporalAttentionModule, SpatialTemporalResidual


class DetectionHead(nn.Module):
    """
    Простая detection head: features -> [boxes, scores]
    Input:  [B, C, H, W]
    Output: [B, H*W, 5+num_classes] (cx, cy, w, h, conf, cls...)
    """
    def __init__(self, in_channels, num_classes=80, temporal_mode='tam', model_size='n', num_heads=8, dropout=0.1, max_T=4):
        super().__init__()
        assert temporal_mode in ('tam', 'last', 'mean')
        self.temporal_mode = temporal_mode
        self.num_classes = num_classes
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.BatchNorm2d(in_channels // 2),
            nn.SiLU(),
        )
        
        # Regression: cx, cy, w, h
        self.reg_head = nn.Conv2d(in_channels // 2, 4, 1)
        # Classification + confidence
        self.cls_head = nn.Conv2d(in_channels // 2, num_classes + 1, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        feat = self.conv(x)

        reg = self.reg_head(feat)  # [B, 4, H, W]
        cls = self.cls_head(feat)  # [B, num_classes+1, H, W]

        # Reshape: [B, H*W, 4+num_classes+1]
        reg = reg.permute(0, 2, 3, 1).reshape(B, H * W, 4)
        cls = cls.permute(0, 2, 3, 1).reshape(B, H * W, self.num_classes + 1)

        return torch.cat([reg, cls], dim=-1)  # [B, H*W, 5+num_classes]


class HSTANet(nn.Module):
    """
    Hybrid Spatio-Temporal Attention Network
    
    Architecture:
        [B, T, 3, H, W]
              ↓
        YOLOv8 Backbone (shared weights, per frame)
              ↓
        FPN: P3[64], P4[128], P5[256]
              ↓
        Temporal Attention Module (per FPN level)
              ↓
        Detection Head (на последнем кадре T-1)
              ↓
        Multi-scale predictions
    """
    def __init__(self, num_classes=80, model_size='n', num_heads=8, dropout=0.1,
             max_T=4, temporal_mode='tam', tam_levels=(0, 1, 2)):
        super().__init__()
        assert temporal_mode in ('tam', 'last', 'mean', 'tam2')
        self.temporal_mode = temporal_mode
        # FPN levels (0=P3, 1=P4, 2=P5) that get the tam2 temporal module; the others use the last frame only.
        self.tam_levels = tuple(sorted(set(int(l) for l in tam_levels)))
        assert self.tam_levels and set(self.tam_levels) <= {0, 1, 2}, 'tam_levels must be a subset of {0,1,2}'
        self.num_classes = num_classes
        
        # Backbone
        self.backbone = YOLOv8Backbone(model_size=model_size)
        
        # Temporal Attention для каждого FPN уровня
        self.tam_p3 = TemporalAttentionModule(channels=64,  num_heads=4, dropout=dropout, max_T=max_T)
        self.tam_p4 = TemporalAttentionModule(channels=128, num_heads=8, dropout=dropout, max_T=max_T)
        self.tam_p5 = TemporalAttentionModule(channels=256, num_heads=8, dropout=dropout, max_T=max_T)
        
        if temporal_mode == 'tam2':
            cfg = {0: (64, 4), 1: (128, 4), 2: (256, 8)}          # level -> (channels, heads)
            for l in self.tam_levels:                             # module names kept: tam2_p3 / p4 / p5
                setattr(self, f'tam2_p{l + 3}',
                        SpatialTemporalResidual(cfg[l][0], grid=10, num_heads=cfg[l][1], max_T=max_T, dropout=dropout))
        
        # Detection heads (multi-scale)
        self.head_p3 = DetectionHead(in_channels=64,  num_classes=num_classes)
        self.head_p4 = DetectionHead(in_channels=128, num_classes=num_classes)
        self.head_p5 = DetectionHead(in_channels=256, num_classes=num_classes)

    def forward(self, x):
        if self.temporal_mode == 'last':
            x = x[:, -1:]                      # только текущий кадр
        fpn = self.backbone(x)                 # {'P3': [B,T,C,H,W], ...}

        if self.temporal_mode == 'tam':
            p3 = self.tam_p3(fpn['P3'])[:, -1]
            p4 = self.tam_p4(fpn['P4'])[:, -1]
            p5 = self.tam_p5(fpn['P5'])[:, -1]
        elif self.temporal_mode == 'tam2':
            outs = []
            for l, k in enumerate(('P3', 'P4', 'P5')):
                m = getattr(self, f'tam2_p{l + 3}', None)         # None -> level without temporal module
                outs.append(m(fpn[k]) if m is not None else fpn[k][:, -1])
            p3, p4, p5 = outs
        elif self.temporal_mode == 'mean':
            p3, p4, p5 = (fpn[k].mean(dim=1) for k in ('P3', 'P4', 'P5'))
        else:                                  # 'last'
            p3, p4, p5 = (fpn[k][:, -1] for k in ('P3', 'P4', 'P5'))

        return [self.head_p3(p3), self.head_p4(p4), self.head_p5(p5)]
    
def load_with_pe_expand(model, state, strict=True):
    own = model.state_dict()
    state = dict(state)
    for k, v in state.items():
        if 'temporal_pe' in k and k in own and own[k].shape != v.shape:
            new = own[k].clone()
            new[:, :v.shape[1], :] = v
            state[k] = new
    res = model.load_state_dict(state, strict=strict)
    if not strict:
        print('missing keys:', res.missing_keys[:6], '...')   # должны быть только tam2_*

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = HSTANet(num_classes=80, model_size='n').to(device)
    
    # Тест: batch=2, T=4, 640x640
    x = torch.randn(2, 4, 3, 640, 640).to(device)
    
    with torch.no_grad():
        preds = model(x)
    
    print('HSTANet predictions:')
    for i, p in enumerate(preds):
        print(f'  Scale {i+1}: {p.shape}')
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'Params: {trainable:,} trainable / {total:,} total')
    
    # Memory usage
    if device == 'cuda':
        mem = torch.cuda.memory_allocated() / 1024**2
        print(f'VRAM used: {mem:.1f} MB')
    
    print('HSTANet OK')