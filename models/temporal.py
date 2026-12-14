import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalAttentionModule(nn.Module):
    """
    Cross-frame attention: каждый кадр attending ко всем T кадрам.
    Input:  [B, T, C, H, W]
    Output: [B, T, C, H, W]
    """
    def __init__(self, channels, num_heads=8, dropout=0.1, max_T=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        # Positional encoding для T кадров
        self.temporal_pe = nn.Parameter(torch.randn(1, max_T, channels))
        
        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x):
        B, T, C, H, W = x.shape
        
        # Flatten spatial: [B, T, C, H, W] -> [B, T, C*H*W] -> усредняем по пространству
        # Используем global average pooling для экономии памяти
        x_pooled = x.mean(dim=(-2, -1))  # [B, T, C]
        
        # Добавляем temporal positional encoding
        x_pooled = x_pooled + self.temporal_pe[:, :T, :]
        
        # Self-attention по T кадрам
        attn_out, _ = self.attn(x_pooled, x_pooled, x_pooled)
        x_pooled = self.norm1(x_pooled + attn_out)
        
        # FFN
        ffn_out = self.ffn(x_pooled)
        x_pooled = self.norm2(x_pooled + ffn_out)
        
        # Broadcast обратно в пространство: [B, T, C] -> [B, T, C, H, W]
        attn_weights = x_pooled.unsqueeze(-1).unsqueeze(-1)  # [B, T, C, 1, 1]
        x_out = x * torch.sigmoid(attn_weights)  # channel-wise modulation
        
        return x_out

class SpatialTemporalResidual(nn.Module):
    """out = f_last + gate * Residual(cross-attn: текущий кадр -> предыдущие кадры)"""
    def __init__(self, channels, grid=10, num_heads=4, max_T=8, dropout=0.1):
        super().__init__()
        self.grid = grid
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, channels))   # позиция на сетке
        self.time = nn.Parameter(torch.zeros(max_T - 1, channels))       # сколько кадров назад
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.time, std=0.02)
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 2 * channels),
                                 nn.GELU(), nn.Linear(2 * channels, channels))
        self.out = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))         # старт = модель 'last'

    def forward(self, x):                                   # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        cur = x[:, -1]
        if T == 1:
            return cur
        g = self.grid
        pooled = F.adaptive_avg_pool2d(x.flatten(0, 1), g)             # [B*T, C, g, g]
        tok = pooled.view(B, T, C, g * g).permute(0, 1, 3, 2)          # [B, T, g², C]
        q = tok[:, -1] + self.pos                                      # [B, g², C]
        offs = torch.arange(T - 2, -1, -1, device=x.device)            # кадр j -> (T-1-j)-1 назад
        kv = tok[:, :-1] + self.pos.unsqueeze(1) + self.time[offs][None, :, None, :]
        kv = kv.reshape(B, (T - 1) * g * g, C)
        a, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        h = q + a
        h = h + self.ffn(h)
        r = self.out(h.permute(0, 2, 1).reshape(B, C, g, g))
        r = F.interpolate(r, size=(H, W), mode='bilinear', align_corners=False)
        return cur + self.gate * r

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Тест: batch=2, T=4 кадра, 256 каналов, 20x20 feature map (P5 уровень)
    x = torch.randn(2, 4, 256, 20, 20).to(device)
    
    model = TemporalAttentionModule(channels=256, num_heads=8).to(device)
    out = model(x)
    
    print(f'Input:  {x.shape}')
    print(f'Output: {out.shape}')
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
    print('OK')