"""Held-day protocol with group cross-fitting. Run from article/."""
from models import *
import pandas as pd,sys
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
threadpool_limits(2)
sdir=Path('results/models');sdir.mkdir(exist_ok=True,parents=True)
out=Path('results/pred');out.mkdir(exist_ok=True)
a=dict(np.load('input/alfa.npz'))
x=imu(a['x']);d=a['day'];y=tensor(a['y']);Y=a['y'];u=tensor(a['u']);obs=tensor(a['change'])
def contextual(day,cal=None):
    cols={}
    for yr in np.unique(d):
        excluded={yr,day}
        if cal is not None:excluded.add(cal)
        f='_'.join(sorted(excluded))+'.npz'
        v=dict(np.load('results/context/'+f))
        assert not np.isin(d[v['tr']],list(excluded)).any()
        if cal is None:
            h=dict(np.load('results/embedding/'+f))
            assert np.array_equal(v['idx'],h['idx'])
            v['embed']=h['z']
        idx=v['idx'];want=d[idx]==yr
        assert (idx[want]==np.where(d==yr)[0]).all()
        for k,q in v.items():
            if k in ('idx','tr'):continue
            if k not in cols:cols[k]=np.full((len(x),q.shape[1]),np.nan)
            cols[k][idx[want]]=q[want]
    assert all(np.isfinite(q).all() for q in cols.values())
    return {k:tensor(z) for k,z in cols.items()}
def direct(kind,s,train,path):
    seed_all(s)
    net=Classifier(kind).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    train_ix=torch.where(torch.tensor(train,device=dev))[0]
    for i in range(240):
        ids=train_ix[torch.randint(len(train_ix),(128,),device=dev)]
        loss=F.binary_cross_entropy_with_logits(net(x[ids]),y[ids])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    net.eval();torch.save(net.state_dict(),path)
    with torch.no_grad():return torch.cat([net(part) for part in x.split(1024)]).sigmoid().cpu().numpy()
def representations(path):
    enc=Encoder().to(dev);enc.load_state_dict(torch.load(path,map_location=dev,weights_only=True));enc.eval()
    with torch.no_grad():
        return [torch.cat([enc(p) for p in section.split(1024)]) for section in (x[:,:45],x[:,45:])]
def combine(*parts):return torch.cat(parts,1)
def predict(z0,z1,ctx,fit,s,path):
    seed_all(s)
    dat=combine(z0,ctx)
    net=nn.Sequential(nn.Linear(dat.shape[1],64),nn.SiLU(),nn.Linear(64,32)).to(dev)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(150):
        sel=fit[torch.randint(len(fit),(192,),device=dev)]
        loss=F.mse_loss(net(dat[sel]),z1[sel])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    torch.save(net.state_dict(),path)
    with torch.no_grad():return z1-net(dat)
def grade(feat,train,path):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=800,solver='lbfgs'))
    z=feat.cpu().numpy().astype('float64')
    m.fit(z[train],Y[train])
    np.savez_compressed(path,mean=m[0].mean_,scale=m[0].scale_,coef=m[1].coef_,bias=m[1].intercept_)
    return m.predict_proba(z)[:,1]
def evaluate(day,s,mode):
    days=np.unique(d)
    cal=days[(list(days).index(day)+1)%len(days)] if mode=='cal' else None
    te=(d==day);tr=(~te) if cal is None else ((~te)&(d!=cal))
    tune=tr if cal is None else (d==cal)
    tr_t=torch.tensor(tr,device=dev)
    fit=torch.where(torch.tensor(tr&(Y==0)&(np.isnan(a['onset'])|(a['t']<a['onset']-1)),device=dev))[0]
    assert not set(a['seq'][tr])&set(a['seq'][te])
    path=sdir/(('cal_' if mode=='cal' else '')+f'{day}_{s}');path.mkdir(exist_ok=True)
    df=pd.DataFrame({'row':a['row'][te],'sequence':a['seq'][te],'day':day,'t':a['t'][te],'onset':a['onset'][te],'y':Y[te]})
    def record(name,p):
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        df[name]=p[te];df['cut_'+name]=np.quantile(p[tune&(Y==0)],.995)
    if mode=='base':
        for k in ('lstm','tcn'):record(k,direct(k,s,tr,path/(k+'.pt')))
    if mode!='base':
        aux=contextual(day,cal)
        c=scale(u,tr_t);h=scale(tensor(a['x'][:,:45].std(1)),tr_t)
        empty=c[:,:0]
        for source in ([mode] if mode in ('alfa','equal') else (['both'] if mode=='cal' else ['both','logs'])):
            file=f'{source}_{s}_{day}' if source in ('alfa','equal') else f'{source}_{s}'
            z0,z1=representations('results/ssl/'+file+'.pt')
            if mode=='cal':
                variants=['plain','state','cat','kumo','ridge','mlp']
            elif source=='both':
                variants=['plain','history','state','ridge','mlp','cat','kumo','embed']
            else:variants=['plain','kumo']
            for k in variants:
                name=(source+'_' if source!='both' else '')+k
                inputs=empty; extra=empty
                if k=='history':inputs=h;extra=h
                if k=='state':inputs=c;extra=combine(c,obs)
                if k in ('ridge','mlp','cat','kumo'):
                    forecast=aux[k]
                    inputs=combine(c,scale(forecast,tr_t))
                    extra=combine(c,obs,forecast,(obs-forecast).abs())
                if k=='embed':
                    inputs=combine(c,scale(aux[k],tr_t));extra=combine(inputs,obs)
                err=predict(z0,z1,inputs,fit,s,path/(name+'.pt'))
                feat=combine(z0,z1,err,err.abs(),extra)
                record(name,grade(feat,tr,path/(name+'.npz')))
                if k=='plain' and source=='both':
                    plain_err=err
                    record('linear',grade(combine(z0,z1),tr,path/'linear.npz'))
                if k=='kumo' and source=='both':
                    record('late',grade(combine(z0,z1,plain_err,plain_err.abs(),extra),tr,path/'late.npz'))
                    record('response',grade(extra,tr,path/'response.npz'))
    df.to_csv(out/f'{mode}_{s}_{day}.csv',index=False)
    print(day,s,mode,[(k,round(average_precision_score(df.y,df[k]),3)) for k in df.columns[6:] if not k.startswith('cut')],flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        for s in (17,41,83):
            for day in np.unique(d):
                start=time.time();evaluate(day,s,mode);print('seconds',round(time.time()-start,2),flush=True)
