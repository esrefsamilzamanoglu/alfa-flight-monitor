"""Paired day and event audit. No thresholds adjusted on held-out scores."""
from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
p=Path('results')
test=pd.read_csv('alfa/decision_grid.csv').set_index('row')
meta=pd.read_csv('alfa/manifest.csv').set_index('sequence')
models=['lstm','tcn','alfa_plain','alfa_kumo','linear','plain','history','state','ridge','mlp','cat','kumo','embed','late','response','logs_plain','logs_kumo','equal_plain','equal_kumo']
dailies=[];events=[];frames=[];summary=[]
for seed in (17,41,83):
    groups=[]
    for fam in ('base','alfa','ext','equal'):
        files=sorted((p/'pred').glob(f'{fam}_{seed}_*.csv'))
        assert len(files)==5
        df=pd.concat([pd.read_csv(f) for f in files]).set_index('row').sort_index()
        assert df.index.is_unique and len(df)==len(test)
        assert np.array_equal(df.y,test.y) and np.array_equal(df.t,test.second) and np.array_equal(df.sequence,test.sequence)
        groups.append(df if fam=='base' else df.iloc[:,5:])
    df=pd.concat(groups,axis=1)
    df['seed']=seed
    assert set(models)==set(df.columns[5:-1:2])
    frames.append(df)
    for model in models:
        assert df[model].between(0,1).all() and df['cut_'+model].between(0,1).all()
        for day,q in df.groupby('day'):
            dailies.append(dict(seed=seed,day=day,model=model,ap=average_precision_score(q.y,q[model]),roc=roc_auc_score(q.y,q[model]),brier=brier_score_loss(q.y,q[model]),cut=q['cut_'+model].iloc[0]))
        for seq,sub in df.groupby('sequence'):
            t=sub.t.to_numpy(); y=sub.y.to_numpy();onset=sub.onset.iloc[0]
            hi=(sub[model].to_numpy()>=sub['cut_'+model].to_numpy())
            # Carry forward the last observed alarm state over ambiguous pre-onset ticks.
            triggers=hi & np.r_[True,~hi[:-1]]
            valid=triggers&(y==1)
            delay=(t[valid][0]-onset) if valid.any() else np.nan
            events.append(dict(model=model,seed=seed,seq=seq,day=sub.day.iloc[0],family=meta.loc[seq,'family'],
                n_neg=int((y==0).sum()),false=int((triggers&(y==0)).sum()),hit=int(valid.any()),delay=delay,
                early=int(valid.any() and 0<=delay<=3)))
a=pd.DataFrame(dailies);b=pd.DataFrame(events)
for model in models:
    q=a[a.model==model];z=b[b.model==model]; s=z[z.family!='healthy']
    assert len(q)==15 and len(s)==108
    days=q.groupby('day').ap.mean()
    summary.append(dict(model=model,AP=q.ap.mean(),AUROC=q.roc.mean(),Brier=q.brier.mean(),
        min_day=days.min(),max_day=days.max(),std_seed=q.groupby('seed').ap.mean().std(),
        FA_per_hour=3600*z.false.sum()/z.n_neg.sum(),detected=s.hit.sum()/3,early=s.early.sum()/3,
        early_engine=s[s.family=='engine'].early.sum()/3,early_surface=s[s.family=='surface'].early.sum()/3,
        median_hit_delay=s.delay.median(),n_neg=z.n_neg.sum()//3))
pd.concat(frames).to_csv(p/'predictions.csv')
a.to_csv(p/'daily.csv',index=False);b.to_csv(p/'events.csv',index=False)
r=pd.DataFrame(summary)
r.to_csv(p/'summary.csv',index=False)
print(r[['model','AP','AUROC','FA_per_hour','early','early_surface','std_seed']].round(4).to_string(index=False))
# Paired inference contrasts, empirical day range only.
wide=a.pivot(index=['day','seed'],columns='model',values='ap')
delta=wide.apply(lambda x:wide.kumo-x).groupby(level=0).mean()
delta.to_csv(p/'paired_ap.csv')
print(delta[['plain','state','cat','late','embed']].round(4))
# Auxiliary regressor error audit only out of domain, nominal endpoints.
z=dict(np.load('input/alfa.npz'))
errors=[];traces=[]
for day in np.unique(z['day']):
    ctx=dict(np.load(p/'context'/f'{day}.npz'));ix=ctx['idx']
    assert np.all(z['day'][ix]==day)
    tr=ctx['tr'];assert not np.isin(z['day'][tr],day).any() and not z['y'][tr].any()
    for model in ('still','ridge','mlp','cat','kumo'):
        f=ctx[model] if model!='still' else np.zeros_like(ctx['ridge'])
        for k,axis in enumerate(('roll','pitch','yaw')):
            err=np.abs(z['change'][ix,k]-f[:,k])
            errors.append(dict(model=model,day=day,axis=axis,mae=err[z['y'][ix]==0].mean(),fault_mae=err[z['y'][ix]==1].mean()))
    traces.append(pd.DataFrame({'row':z['row'][ix],'t':z['t'][ix],'seq':z['seq'][ix],'day':day,'y':z['y'][ix],**{axis+'_'+var:data[:,k] for k,axis in enumerate(('roll','pitch','yaw')) for var,data in [('observed',z['change'][ix]),('kumo',ctx['kumo']),('lo',ctx['lo']),('hi',ctx['hi']),('cat',ctx['cat'])]}}))
pd.concat(traces).to_csv(p/'responses.csv',index=False)
e=pd.DataFrame(errors);e.to_csv(p/'error.csv',index=False)
print(e.groupby(['model','axis']).mae.mean().unstack())
