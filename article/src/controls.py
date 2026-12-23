"""Parallel low-complexity controls and matched budget local pretraining."""
from evaluate import *
out=Path('results/controls');out.mkdir(exist_ok=True)
for day in np.unique(d):
    te=(d==day);tr=(~te)
    tr_t=torch.tensor(tr,device=dev)
    fit=torch.where(torch.tensor(tr & (Y==0) & (np.isnan(a['onset'])|(a['t']<a['onset']-1)),device=dev))[0]
    aux=contextual(day);c=scale(u,tr_t)
    for s in (17,41,83):
        df=pd.DataFrame({'row':a['row'][te],'day':day,'seed':s,'y':Y[te]})
        path=out/(f'{day}_{s}');path.mkdir(exist_ok=True)
        z0,z1=representations('results/ssl/'+f'equal_{s}_{day}.pt')
        for k in ('state','mlp','ridge','cat'):
            inputs=c;extra=combine(c,obs)
            if k!='state':
                forecast=aux[k]
                inputs=combine(c,scale(forecast,tr_t))
                extra=combine(c,obs,forecast,(obs-forecast).abs())
            err=predict(z0,z1,inputs,fit,s,path/(k+'.pt'))
            feat=combine(z0,z1,err,err.abs(),extra)
            df['equal_'+k]=grade(feat,tr,path/(k+'.npz'))[te]
            df['phys_'+k]=grade(extra,tr,path/('phys_'+k+'.npz'))[te]
        df.to_csv(out/f'{day}_{s}.csv',index=False)
        print(day,s,flush=True)
