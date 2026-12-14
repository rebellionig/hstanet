"""Train one Ultralytics baseline on the exported data, then dump detections (val+test) with the same
code path as HSTANet. Usage: python run_yolo.py --model yolov8n.pt --seed 0"""
import argparse, os, subprocess, sys
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--model', default='yolov8n.pt')           # yolov8n.pt / yolov10n.pt / yolo11n.pt
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--patience', type=int, default=10)
p.add_argument('--batch', type=int, default=16)
p.add_argument('--data', default='yolo_data/data.yaml')
a = p.parse_args()
stem = os.path.splitext(os.path.basename(a.model))[0]
name = f'{stem}_s{a.seed}'
YOLO(a.model).train(data=a.data, imgsz=640, epochs=a.epochs, patience=a.patience, batch=a.batch,
                    seed=a.seed, single_cls=True, project='runs_yolo', name=name, exist_ok=True,
                    workers=0, plots=False, verbose=False)
best = os.path.join('runs_yolo', name, 'weights', 'best.pt')
subprocess.check_call([sys.executable, 'dump_dets.py', '--yolo', best, '--tag', f'yolo_{stem}_s{a.seed}'])
