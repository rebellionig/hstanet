"""Params / FLOPs / latency / FPS per temporal mode. Run with an IDLE GPU."""
import time, torch
from torch.utils.flop_counter import FlopCounterMode
from models.hstanet import HSTANet

DEVICE, T, IMG = 'cuda', 4, 640
MODES = ['last', 'mean', 'tam', 'tam2']


def head_part(m, mode, fpn):
    if mode == 'tam':
        ps = [m.tam_p3(fpn['P3'])[:, -1], m.tam_p4(fpn['P4'])[:, -1], m.tam_p5(fpn['P5'])[:, -1]]
    elif mode == 'tam2':
        ps = [m.tam2_p3(fpn['P3']), m.tam2_p4(fpn['P4']), m.tam2_p5(fpn['P5'])]
    elif mode == 'mean':
        ps = [fpn[k].mean(1) for k in ('P3', 'P4', 'P5')]
    else:
        ps = [fpn[k][:, -1] for k in ('P3', 'P4', 'P5')]
    return [m.head_p3(ps[0]), m.head_p4(ps[1]), m.head_p5(ps[2])]


@torch.no_grad()
def timeit(fn, n=100, warm=30):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def used_params(m, mode):
    return sum(p.numel() for n, p in m.named_parameters()
               if not (n.startswith('tam_p') and mode != 'tam')) / 1e6


print(f'GPU: {torch.cuda.get_device_name(0)}, T={T}, {IMG}x{IMG}, batch 1')
print(f'{"mode":5} {"Params,M":>9} {"GFLOPs":>8} {"naive fp32":>16} {"naive fp16":>16} {"cached fp32":>16}')
x = torch.randn(1, T, 3, IMG, IMG, device=DEVICE)
x1 = torch.randn(1, 1, 3, IMG, IMG, device=DEVICE)
for mode in MODES:
    m = HSTANet(num_classes=1, model_size='n', max_T=8, temporal_mode=mode).to(DEVICE).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    gf = fc.get_total_flops() / 1e9
    l32 = timeit(lambda: m(x))
    def f16():
        with torch.autocast('cuda', dtype=torch.float16): m(x)
    l16 = timeit(f16)
    with torch.no_grad():
        cached = m.backbone(x)
    def step():
        new = m.backbone(x1)
        fpn = {k: torch.cat([cached[k][:, 1:], new[k]], dim=1) for k in cached}
        return head_part(m, mode, fpn)
    lc = timeit(step) if mode != 'last' else timeit(lambda: m(x))
    print(f'{mode:5} {used_params(m, mode):9.2f} {gf:8.1f} '
          f'{l32:7.1f}ms {1000/l32:5.1f}fps {l16:7.1f}ms {1000/l16:5.1f}fps {lc:7.1f}ms {1000/lc:5.1f}fps')
    del m; torch.cuda.empty_cache()
print('naive = backbone recomputed for all T frames every step; cached = only the new frame goes through the backbone.')
print('FLOPs are counted as 2 x MACs by torch FlopCounterMode (conv/matmul/attention).')
