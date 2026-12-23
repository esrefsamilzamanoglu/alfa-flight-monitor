"""Group cross-fitted command-response forecasts. No evaluation-day targets in support."""
import os,sys,time,random,json,itertools,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
sys.path.insert(0,str(Path('../vendor').resolve()))
import sdm
import sdm.models.kumo.tabular.model as module
def cache(repo_id,filename,**kwargs):
    assert repo_id=='nvidia/Kumo-Tabular' and filename=='large/regressor.pt'
    return str(Path('../weights')/repo_id/filename)
module.download_checkpoint=cache
device='cuda'
def kumo(x,y,q):
    frame=pd.DataFrame(np.vstack([x,q]),columns=['f'+str(i) for i in range(x.shape[1])])
    frame['target']=np.r_[y,np.zeros(len(q),np.float32)]
    n=len(x)
    table=sdm.TableTensor.from_pandas(df=frame,stypes={k:'numerical' for k in frame.columns},device=torch.device(device))
    torch.manual_seed(614)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        out=m(x_context=table[:n].drop_columns("target"),y_context=table[:n,"target"],x_query=table[n:].drop_columns("target"),num_estimators=1)
    return out.to_pandas()[['q100','q500','q900']].to_numpy()
if __name__=='__main__':
    torch.manual_seed(614);random.seed(614);np.random.seed(614)
    m=sdm.models.KumoTabular(task='regression',size='large',device=device).eval()
    a=dict(np.load('input/alfa.npz'))
    d=a['day']; days=np.unique(d);seq=a['seq']; y=a['y']
    u=a['u'].astype('float32');change=a['change'].astype('float32')
    dest=Path('results/context');dest.mkdir(exist_ok=True,parents=True)
    groups=[(day,) for day in days]+list(itertools.combinations(days,2))
    if '--calibrate' in sys.argv:groups.extend(itertools.combinations(days,3))
    for j,excl in enumerate(groups):
        f=dest/('_'.join(excl)+'.npz')
        if f.exists():continue
        start=time.time()
        mask=np.isin(d,excl)
        # exclude any endpoint within 1 s of a known onset for the nominal reference.
        tr=np.where((~mask)&(y==0)&((a['t']<a['onset']-1)|np.isnan(a['onset'])))[0]
        tr=np.random.default_rng(123+j).choice(tr,min(1024,len(tr)),replace=False)
        test=np.where(mask)[0]
        assert not set(seq[tr])&set(seq[test])
        x,target,q=u[tr],change[tr],u[test]
        data=dict(idx=test,tr=tr)
        for name,reg in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=10))),
                          ('mlp',make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,24),max_iter=90,random_state=614))),
                          ('cat',CatBoostRegressor(loss_function='MultiRMSE',iterations=120,depth=5,random_seed=614,thread_count=3,verbose=False,allow_writing_files=False))]:
            data[name]=reg.fit(x,target).predict(q).astype('float32')
        quant=np.stack([kumo(x,target[:,k],q) for k in range(3)],axis=1)
        assert np.isfinite(quant).all() and np.all(np.diff(quant,axis=-1)>=-1e-4)
        data.update(kumo=quant[:,:,1],lo=quant[:,:,0],hi=quant[:,:,2])
        np.savez_compressed(f,**data)
        print(f.name,len(tr),len(test),round(time.time()-start,2),flush=True)
