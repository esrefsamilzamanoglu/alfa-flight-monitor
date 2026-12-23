"""Inspect Kumo-L row representation while solving the roll regression task."""
import context as c
from pathlib import Path
import numpy as np,torch
torch.manual_seed(614)
model=c.m=c.sdm.models.KumoTabular(task='regression',size='large',device='cuda').eval()
layer=next(iter(model.models.values())).row_project
storage=[]
def hook(mod,inp,out):
    storage.append(out.detach().float().cpu().reshape(-1,1024).numpy())
handle=layer.register_forward_hook(hook)
a=dict(np.load('input/alfa.npz')); d=Path('results/embedding');d.mkdir(parents=True,exist_ok=True)
P=np.linalg.qr(np.random.default_rng(2026).normal(size=(1024,16)))[0].astype('float32')
for p in sorted(Path('results/context').glob('*.npz')):
    info=dict(np.load(p)); tr=info['tr']; ids=info['idx']
    storage.clear()
    out=c.kumo(a['u'][tr].astype('float32'),a['change'][tr,0].astype('float32'),a['u'][ids].astype('float32'))
    print(p.name,[v.shape for v in storage],np.abs(out[:,1]-info['kumo'][:,0]).max(),flush=True)
    assert len(storage)==1 and len(storage[0])==len(tr)+len(ids)
    z=storage[0][len(tr):]@P
    assert np.isfinite(z).all() and z.std()>0
    np.savez_compressed(d/p.name,z=z,idx=ids)
handle.remove()
