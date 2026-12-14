import torch
from torch.utils.data import DataLoader
from models.hstanet import HSTANet
from data.dataset import MOT17ClipDataset, collate_fn
from evaluate import evaluate

DEVICE = 'cuda'
ckpt = torch.load('checkpoints/ablation_T4_tam2_s0.pt', map_location=DEVICE)
model = HSTANet(num_classes=1, model_size='n', max_T=ckpt.get('max_T', 4),
                temporal_mode='tam2').to(DEVICE)
model.load_state_dict(ckpt['model_state'])
model.eval()

ds = MOT17ClipDataset(root='data/mot17', split='train', T=4, img_size=640,
                      detector='DPM', stride=4, seq_names=['MOT17-09-DPM'])
loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

def run(tag):
    ap50, p, r, f1, _ = evaluate(model, loader, DEVICE, 640,
                                 iou_thresh=0.5, conf_thresh=0.01, nms_iou=0.5)
    ap75, _, _, _, _ = evaluate(model, loader, DEVICE, 640,
                                iou_thresh=0.75, conf_thresh=0.01, nms_iou=0.5)
    print(f'{tag}: AP50={ap50*100:.2f} AP75={ap75*100:.2f} F1={f1*100:.2f} '
          f'mAP={(ap50+ap75)*50:.2f}')

gates = [model.tam2_p3.gate, model.tam2_p4.gate, model.tam2_p5.gate]
saved = [g.data.clone() for g in gates]

run('gate как обучен')
for g in gates: g.data.zero_()
run('gate = 0 (один кадр)')
for g, s in zip(gates, saved): g.data.copy_(s * 3)
run('gate x3')