import torch
from models.hstanet import HSTANet

def load_with_pe_expand(model, state):
    own = model.state_dict()
    state = dict(state)
    for k, v in state.items():
        if 'temporal_pe' in k and k in own and own[k].shape != v.shape:
            new = own[k].clone()
            new[:, :v.shape[1], :] = v
            state[k] = new
    model.load_state_dict(state)

ckpt = torch.load('checkpoints/v04_T4.pt', map_location='cuda')

model = HSTANet(num_classes=1, model_size='n', max_T=8).cuda()
load_with_pe_expand(model, ckpt['model_state'])
model.eval()

# 1) все три T проходят
for T in (2, 4, 8):
    x = torch.randn(1, T, 3, 640, 640).cuda()
    with torch.no_grad():
        out = model(x)
    print(T, [tuple(o.shape) for o in out])

# 2) sanity check: при T=4 расширенная модель == старая модель
old = HSTANet(num_classes=1, model_size='n').cuda()
old.load_state_dict(ckpt['model_state'])
old.eval()
x = torch.randn(1, 4, 3, 640, 640).cuda()
with torch.no_grad():
    a, b = old(x), model(x)
print('max diff (T=4):', max((p - q).abs().max().item() for p, q in zip(a, b)))