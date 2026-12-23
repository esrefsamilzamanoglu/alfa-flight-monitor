"""Consolidate original records with the separately instrumented CPU experiments. Run from journal/."""
import numpy as np,pandas as pd,json,itertools,sys,hashlib,platform
from pathlib import Path
import sklearn
from sklearn.metrics import average_precision_score as ap,roc_auc_score as roc
R=Path('../results');A=Path('analysis')
primary=(17,41,83)
def table(name,df):df.to_csv(A/(name+'.csv'),index=False,float_format='%.10g')
replay='--from-scores' in sys.argv
if replay:
    ssl=pd.read_csv(A/'original_history.csv')
    assert len(ssl)==504
else:
    records=[]
    for file in sorted((R/'ssl').glob('*.json')):
        name=file.stem.split('_');n=240 if name[0]=='alfa' else 720
        hist=json.loads(file.read_text())
        assert [r[0] for r in hist]==[1]+list(range(40,n+1,40))
        for it,mse,reg,sd in hist:
            records.append(dict(source=name[0],seed=int(name[1]),exclude=name[2] if len(name)>2 else 'none',step=it,mse=mse,reg=reg,sd=sd,objective=.9*mse+.1*reg))
    ssl=pd.DataFrame(records);assert len(ssl)==504
    table('original_history',ssl)
print('SSL',ssl.groupby('source').apply(lambda q:q[q.step==q.step.max()][['mse','reg','sd','objective']].mean()).round(5))
cpu=pd.read_csv(A/'cpu_history.csv')
assert len(cpu)==15*(16*3+13*2)
table('cpu_summary',cpu.groupby(['model','step'])[['train','valid']].mean().reset_index())
print('validation',cpu.groupby(['model','step']).valid.mean().groupby(level=0).idxmin())

manifest=pd.read_csv('../alfa/manifest.csv').set_index('sequence')
if replay:
    ranks=pd.read_csv(R/'predictions.csv')
    models=[k for k in ranks if k not in ['row','sequence','day','t','onset','y','seed']]
    allrows=pd.DataFrame([dict(model=k,seed=s,day=d,ap=ap(g.y,g[k]),roc=roc(g.y,g[k]))
        for (d,s),g in ranks.groupby(['day','seed']) for k in models])
else:
    q=pd.read_csv(R/'daily.csv')
    d1=pd.read_csv(R/'controls_daily.csv')
    d1=d1[(d1.variant!='both')& (d1.model!='kumo')].copy()
    d1['model']=d1.variant+'_'+d1.model
    d1=d1.rename(columns={'AP':'ap','AUROC':'roc'})
    allrows=pd.concat([q[['model','seed','day','ap','roc']],d1[['model','seed','day','ap','roc']]])
assert len(allrows)==27*15
table('orin_daily',allrows)
rec=[]
for k,g in allrows.groupby('model'):
    days=g.groupby('day').ap.mean()
    rec.append(dict(model=k,AP=days.mean(),ROC=g.roc.mean(),seedSD=g.groupby('seed').ap.mean().std(),**days.to_dict()))
table('orin_aggregate',pd.DataFrame(rec))
if replay:
    angles=pd.read_csv(R/'responses.csv')
    e=[]
    for day,df in angles.groupby('day'):
        def axes(name):
            return df[[axis+'_'+name for axis in ['roll','pitch','yaw']]].to_numpy(dtype=np.float32)
        y=df.y.to_numpy()
        for k in ['still','kumo','ridge','mlp','cat']:
            pred=axes(k) if k!='still' else 0.0
            res=np.abs(axes('observed')-pred).mean(1)
            e.append(dict(day=day,method=k,mae0=res[y==0].mean(),mae1=res[y==1].mean(),residualAP=ap(y,res),residualROC=roc(y,res)))
else:
    data=np.load('../input/alfa.npz')
    e=[]
    for day in np.unique(data['day']):
        a=dict(np.load(R/'context'/(day+'.npz')));idx=a['idx'];y=data['y'][idx]
        for k in ['still','kumo','ridge','mlp','cat']:
            pred=a[k] if k!='still' else np.zeros_like(a['mlp'])
            v=data['change'][idx]-pred
            res=np.abs(v).mean(1)
            e.append(dict(day=day,method=k,mae0=res[y==0].mean(),mae1=res[y==1].mean(),residualAP=ap(y,res),residualROC=roc(y,res)))
e=pd.DataFrame(e);table('residual_only',e)
print('residual',e.groupby('method').mean(numeric_only=True).round(5))
ref=pd.read_csv(R/'cal_oof.csv').sort_values(['seed','row'])
met=pd.read_csv(R/'cal_metrics.csv').set_index('model')
dcal=pd.read_csv(A/'matched_cal.csv.gz')
cols=list(dcal.columns[8:])
oper=[];event=[];cuts=[]
for (day,seed),g in dcal.groupby(['test_day','seed']):
    neg=(g.day!=day)&(g.y==0)
    te=g[g.day==day].sort_values('row')
    v=ref[(ref.day==day)&(ref.seed==seed)]
    assert np.array_equal(te.row.values,v.row.values)
    for k in ('kumo','mlp','state'):
        assert np.array_equal(te.y.values,v.y.values) and np.isfinite(te['external_'+k].values).all()
    seq=te.seq.to_numpy();t=te.t.to_numpy();onset=te.onset.to_numpy()
    target=te.y.to_numpy();reset=seq!=np.roll(seq,1);reset[0]=True
    gap=(~reset)&(np.diff(t,prepend=t[0])>1.01)
    for k in cols:
        p=te[k].to_numpy()
        for z in [.95,.975,.99,.995,.999,1.0]:
            cut=g.loc[neg,k].quantile(z)
            cuts.append(dict(model=k,day=day,seed=seed,quantile=z,threshold=cut))
            hi=p>=cut
            edge=hi&(reset|~np.roll(hi,1))
            hit=edge&(target==1)
            early=hit&(t-onset<=3)
            oper.append(dict(model=k,day=day,seed=seed,quantile=z,neg=sum(target==0),false=sum(edge&(target==0)),hits=len(set(seq[hit])),early=len(set(seq[early])),strict=len(set(seq[early&(~gap)]))))
            if z==.995:
                for s in np.unique(seq):
                    u=seq==s
                    delay=(t-onset)[u&hit]
                    event.append(dict(model=k,day=day,seed=seed,seq=s,family=manifest.loc[s,'family'],negative=sum(u&(target==0)),false=sum(u&edge&(target==0)),any=int(len(delay)>0),early=int((u&early).any()),delay=delay[0] if len(delay) else np.nan))
table('thresholds',pd.DataFrame(cuts));ev=pd.DataFrame(event);table('cpu_events',ev)
agg=pd.DataFrame(oper).groupby(['model','quantile'])[['neg','false','hits','early','strict']].sum().reset_index()
agg['FAh']=3600*agg.false/agg.neg
for k in ['early','hits','strict','false','neg']:agg[k]=agg[k]/3
assert (agg.neg==3859).all()
table('alarm_sweep',agg)
print('alerts',agg[agg['quantile']==.995].round(3).to_string(index=False))
score=agg[agg['quantile']==.995].set_index('model')
for k in ('kumo','state','mlp'):
    print('CPU and original alarm counts',k,score.loc['external_'+k,'early'],met.loc[k,'early'])
matches=pd.read_csv(A/'matched_rank.csv.gz')
assert len(matches)==20*4625
scores=[]
for (day,seed),g in matches.groupby(['day','seed']):
    for k in cols+['local_'+v for v in ['state','mlp','kumo','direct_state','direct_mlp','direct_kumo']]:
        if g[k].isna().all():continue
        scores.append(dict(model=k,day=day,seed=seed,ap=ap(g.y,g[k]),roc=roc(g.y,g[k])))
scores=pd.DataFrame(scores);table('matched_daily',scores)
score3=scores[scores.seed.isin(primary)]
tab=score3.groupby(['model','day']).ap.mean().unstack()
tab['mean']=tab.mean(axis=1);tab['roc']=score3.groupby('model').roc.mean()
print(tab.round(4).to_string());table('matched_aggregate',tab.reset_index())
z=scores[scores.model=='random_mlp'].groupby('seed').ap.mean()
print('random mlp',z.describe().round(5))
wide=score3.pivot(index=['day','seed'],columns='model',values='ap').groupby(level=0).mean()
draw=np.array(list(itertools.product(range(5),repeat=5)))
comp=[]
def paired(k,u,v):
    a=(k[u]-k[v]).values
    l,h=np.percentile(a[draw].mean(1),[2.5,97.5])
    comp.append(dict(first=u,second=v,mean=a.mean(),low=l,high=h,positive_days=sum(a>0)))
for u,v in [('random_mlp','external_mlp'),('random_mlp','local_mlp'),('random_mlp','physical_mlp'),('random_mlp','random_direct_mlp'),('random_mlp','random_state'),('local_mlp','external_mlp'),('external_mlp','external_direct_mlp')]:
    paired(wide,u,v)
p=allrows.pivot(index=['day','seed'],columns='model',values='ap').groupby(level=0).mean()
for u,v in [('kumo','state'),('kumo','mlp'),('kumo','late'),('mlp','state'),('state','plain'),('state','phys_state'),('equal_mlp','equal_kumo'),('mlp','phys_mlp')]:paired(p,u,v)
j=pd.DataFrame(comp);print(j.round(5).to_string(index=False));table('paired',j)
print('max day-level absolute AP difference',np.max(np.abs(wide.external_mlp-p.mlp)))
print('iteration',pd.read_csv(A/'iteration_check.csv').groupby('limit').mae.mean())
(A/'environment.txt').write_text('Independent audit environment\nPython '+platform.python_version()+'\nNumPy '+np.__version__+'\npandas '+pd.__version__+'\nscikit-learn '+sklearn.__version__+'\n')
print('validated')
