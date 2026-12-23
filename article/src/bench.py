"""Online replay from computed features, batch one, same ALFA support as in training."""
import context as c
from models import *
import pandas as pd
from copy import deepcopy
import sys
day='2018-07-18';s=17
a=dict(np.load('input/alfa.npz'));m=a['day']!=day
ref=dict(np.load('results/context/'+day+'.npz'));tr=ref['tr']
ids=ref['idx']; row_order=np.argsort(a['row'][ids]);ids=ids[row_order][:54]
assert len(set(a['seq'][ids]))==1
S=c.sdm
def table(vals):
    return S.TableTensor.from_tensor(tensor(vals),columns=['f'+str(i) for i in range(vals.shape[1])])
models=[];u=a['u'].astype('float32');obs=a['change'].astype('float32')
def setup():
    for k in range(3):
        reg=S.models.KumoTabular(task='regression',size='large',device=dev).eval()
        torch.manual_seed(614)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            reg.fit(table(u[tr]),S.TableTensor.from_tensor(tensor(obs[tr,k:k+1]),columns=['target']),num_estimators=1)
        models.append(reg)
def forecast(i):
    q=table(u[i:i+1])
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        return torch.stack([r.predict(q).numerical[0,499] for r in models])[None,:].float()
def stat(arr):
    z=tensor(arr[m]);return (z.mean(0),z.std(0).clamp(min=1e-4))
def normalize(x,params):return ((x-params[0])/params[1]).clamp(-8,8)
aux=np.zeros_like(obs)
for test in np.unique(a['day']):
    v=dict(np.load('results/context/'+'_'.join(sorted({day,test}))+'.npz'))
    use=a['day'][v['idx']]==test
    aux[v['idx'][use]]=v['kumo'][use]
p1,p2=stat(u),stat(aux)
mlp=c.make_pipeline(c.StandardScaler(),c.MLPRegressor(hidden_layer_sizes=(48,24),max_iter=90,random_state=614))
mlp.fit(u[tr],obs[tr])
mlpaux=np.zeros_like(obs)
for test in np.unique(a['day']):
    v=dict(np.load('results/context/'+'_'.join(sorted({day,test}))+'.npz'))
    use=a['day'][v['idx']]==test
    mlpaux[v['idx'][use]]=v['mlp'][use]
p3=stat(mlpaux)
zmodel=Encoder().to(dev).eval()
zmodel.load_state_dict(torch.load(f'results/ssl/both_{s}.pt',weights_only=True,map_location=dev))
folder=Path('results/models')/f'{day}_{s}'
def loadnet(name):
    weights=torch.load(folder/(name+'.pt'),weights_only=True,map_location=dev)
    q=nn.Sequential(nn.Linear(weights['0.weight'].shape[1],64),nn.SiLU(),nn.Linear(64,32)).to(dev).eval()
    q.load_state_dict(weights)
    lg={k:tensor(v) for k,v in dict(np.load(folder/(name+'.npz'))).items()}
    return q,lg
@torch.no_grad()
def forward(name,i,model,lg):
    xt=imu(a['x'][i:i+1]);z0=zmodel(xt[:,:45]);z1=zmodel(xt[:,45:])
    x0=[z0];extra=[]
    if name!='plain':
        state=normalize(tensor(u[i:i+1]),p1)
        actual=tensor(obs[i:i+1]);x0.append(state);extra=[state,actual]
        if name in ('kumo','mlp'):
            mu=forecast(i) if name=='kumo' else tensor(mlp.predict(u[i:i+1]))
            x0.append(normalize(mu,p2 if name=='kumo' else p3))
            extra.extend([mu,(actual-mu).abs()])
    delta=z1-model(torch.cat(x0,1))
    inp=torch.cat([z0,z1,delta,delta.abs(),*extra],1)
    z=(inp-lg['mean'])/lg['scale']
    return torch.sigmoid(z@lg['coef'].T+lg['bias']).item()
if __name__=='__main__':
    base=pd.read_csv(f'results/pred/ext_{s}_{day}.csv').set_index('row')
    records=[]
    for name in ('plain','state','mlp','kumo'):
        if name=='kumo':
            setup()
            print('cached check',forecast(ids[0]),aux[ids[0]],flush=True)
        net,lg=loadnet(name)
        for idx,i in enumerate(ids):
            torch.cuda.synchronize()
            t0=time.perf_counter_ns()
            p=forward(name,i,net,lg)
            torch.cuda.synchronize()
            dt=(time.perf_counter_ns()-t0)/1e6
            records.append(dict(name=name,row=int(a['row'][i]),warmup=int(idx<6),ms=dt,p=p,batch_p=base.loc[a['row'][i],name]))
        frames=pd.DataFrame(records)
        frames.to_csv('results/timing.csv',index=False)
        chunk=frames[(frames.name==name)&(frames.warmup==0)]
        print(name,'median',chunk.ms.median(),'P95',chunk.ms.quantile(.95),'max error',(chunk.p-chunk.batch_p).abs().max(),flush=True)
