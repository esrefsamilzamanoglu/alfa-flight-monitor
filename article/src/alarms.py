"""Validation day is the cyclic successor of test day. Event count at fixed validation quantile."""
import sys
import numpy as np,pandas as pd
from pathlib import Path
p=Path('results')
meta=pd.read_csv('alfa/manifest.csv').set_index('sequence')
ev=[];stats=[];pred=[]
names=['plain','state','cat','kumo','late','response','linear','mlp','ridge']
replay='--from-scores' in sys.argv
if replay:
    saved=pd.read_csv(p/'cal_oof.csv')
for seed in [17,41,83]:
    if replay:
        df=saved[saved.seed==seed].sort_values('row').copy()
    else:
        ff=sorted((p/'pred').glob(f'cal_{seed}_*.csv'))
        assert len(ff)==5
        df=pd.concat([pd.read_csv(f) for f in ff]).sort_values('row')
    assert np.array_equal(df.row,np.arange(4625))
    df['seed']=seed;pred.append(df)
    for model in names:
        for seq,q in df.groupby('sequence'):
            t=q.t.to_numpy()
            z=q.y.to_numpy()
            hi=(q[model]>=q['cut_'+model]).to_numpy()
            edge=hi&np.r_[True,~hi[:-1]]
            early=(t-q.onset.iloc[0]<=3)&(z==1)
            gap=np.r_[False,np.diff(t)>1.01]
            detected=t[edge&(z==1)]-q.onset.iloc[0]
            ev.append(dict(model=model,seed=seed,seq=seq,family=meta.loc[seq,'family'],day=q.day.iloc[0],n_neg=sum(z==0),
                false=int(sum(edge&(z==0))),any=int(len(detected)>0),early=int((early&edge).any()),
                conservative=int((early&edge&(~gap)).any()),delay=detected[0] if len(detected) else np.nan))
b=pd.DataFrame(ev)
for m in names:
    z=b[b.model==m]
    event=z[z.family!='healthy'];h=z[z.family=='healthy']
    stats.append(dict(model=m,FA_h=3600*z.false.sum()/z.n_neg.sum(),n_neg=int(z.n_neg.sum()/3),
        n_false=z.false.sum()/3,hits=event['any'].sum()/3,early=event.early.sum()/3,strict=event.conservative.sum()/3,
        engine=z[z.family=='engine'].early.sum()/3,surface=z[z.family=='surface'].early.sum()/3,
        healthy_reached=(h.false>0).sum()/3,delay_hit=event.delay.median()))
b.to_csv(p/'cal_events.csv',index=False)
if not replay:pd.concat(pred).to_csv(p/'cal_oof.csv',index=False)
s=pd.DataFrame(stats);s.to_csv(p/'cal_metrics.csv',index=False)
print(s.round(3).to_string(index=False))
