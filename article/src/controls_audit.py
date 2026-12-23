from pathlib import Path
from sklearn.metrics import average_precision_score,roc_auc_score
import pandas as pd, numpy as np
p=Path('results')
d=pd.concat([pd.read_csv(f) for f in sorted((p/'controls').glob('*.csv'))])
b=pd.read_csv(p/'predictions.csv')
q=d.merge(b[['row','day','seed','y','response','kumo','equal_kumo','mlp','state','cat','ridge']],on=['row','day','seed','y'],validate='one_to_one')
assert len(q)==4625*3
q=q.rename(columns={'response':'phys_kumo'})
models=['state','mlp','ridge','cat','kumo']
out=[]
for k in models:
 for lab in ['phys_','','equal_']:
    key=lab+k
    for (day,seed),s in q.groupby(['day','seed']):
        out.append(dict(model=k,variant=lab.strip('_') or 'both',day=day,seed=seed,AP=average_precision_score(s.y,s[key]),AUROC=roc_auc_score(s.y,s[key])))
a=pd.DataFrame(out)
a.to_csv(p/'controls_daily.csv',index=False)
print(a.groupby(['model','variant']).AP.mean().unstack())
print(a[a.variant=='equal'].groupby(['day','model']).AP.mean().unstack())
print(a[a.variant=='equal'].groupby(['seed','model']).AP.mean().unstack())
