"""Params / GFLOPs / latency of baselines (batch 1, 640, fp32, fused, median of 300 timed runs)."""
import sys, time, statistics, torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
for path in sys.argv[1:] or ['yolov8n.pt']:
    m = YOLO(path).model.to(dev).eval().float()
    try: m = m.fuse(verbose=False)
    except Exception: pass
    x = torch.rand(1, 3, 640, 640, device=dev); ts = []
    with torch.inference_mode():
        for _ in range(100): m(x)                      # warm-up (GPU clocks)
        for _ in range(300):
            if dev == 'cuda': torch.cuda.synchronize()
            t = time.perf_counter(); m(x)
            if dev == 'cuda': torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    ms = statistics.median(ts)
    print(f'{path}: params {sum(p.numel() for p in m.parameters())/1e6:.2f}M  GFLOPs {get_flops(m, 640):.1f}  '
          f'{ms:.1f} ms median ({1000/ms:.0f} FPS, forward only, no NMS)')
