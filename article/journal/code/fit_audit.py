"""Instrumented, independent CPU replications. No test-set feedback. Run from article/."""
import sys, pathlib, time
sys.path.insert(0,'src')
from evaluate import *
from sklearn.metrics import average_precision_score, log_loss
from sklearn.neural_network import MLPRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning
from collections import Counter
assert dev=='cpu'
out=Path('journal/analysis')
torch.set_num_threads(2)
trace=[];ncontrols=[];resp=[]
def add(model,day,cal,s,it,training,validation,metric):
    trace.append(dict(model=model,test=day,validation=cal,seed=s,step=it,train=float(training),valid=float(validation),loss=metric))
def audit(s,day,cal,aux):
    train=(d!=day)&(d!=cal); val=(d==cal)
    nom=(Y==0)&(np.isnan(a['onset'])|(a['t']<a['onset']-1))
    fit=torch.where(tensor(train&nom)>0)[0]
    trt=tensor(train)>0
    c=scale(u,trt)
    vnom=torch.where(tensor(val&nom)>0)[0]
    z0,z1=representations(f'results/ssl/both_{s}.pt')
    for k in ('state','kumo','mlp'):
        seed_all(s)
        dat=combine(z0,c) if k=='state' else combine(z0,c,scale(aux[k],trt))
        net=nn.Sequential(nn.Linear(dat.shape[1],64),nn.SiLU(),nn.Linear(64,32))
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        for i in range(151):
            if i%10==0:
                with torch.no_grad():
                    add(k,day,cal,s,i,F.mse_loss(net(dat[fit]),z1[fit]),F.mse_loss(net(dat[vnom]),z1[vnom]),'MSE')
            if i<150:
                sel=fit[torch.randint(len(fit),(192,))]
                loss=F.mse_loss(net(dat[sel]),z1[sel]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for k in ('lstm','tcn'):
        seed_all(s)
        net=Classifier(k)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        ti=torch.where(trt)[0];vi=torch.where(tensor(val)>0)[0]
        def bce(idx):
            return F.binary_cross_entropy_with_logits(torch.cat([net(x[q]) for q in idx.split(512)]),y[idx])
        for i in range(241):
            if i%20==0:
                with torch.no_grad():
                    add(k,day,cal,s,i,bce(ti),bce(vi),'BCE')
            if i<240:
                ids=ti[torch.randint(len(ti),(128,))]
                loss=bce(ids);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
def control(s,day,aux):
    train=d!=day;test=~train;trt=tensor(train)>0
    nom=(Y==0)&(np.isnan(a['onset'])|(a['t']<a['onset']-1))
    fit=torch.where(tensor(train&nom)>0)[0]
    c=scale(u,trt)
    seed_all(s)
    enc=Encoder().eval()
    with torch.no_grad():
        z0,z1=[torch.cat([enc(p) for p in section.split(1024)]) for section in (x[:,:45],x[:,45:])]
    res=dict(seed=s,day=day)
    def assess(ft,key):
        z=ft.cpu().detach().numpy().astype('float64')
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=800,solver='lbfgs'))
        m.fit(z[train],Y[train]);score=m.predict_proba(z[test])[:,1]
        res[key]=average_precision_score(Y[test],score)
    for k in ('state','kumo','mlp'):
        seed_all(s)
        dat=combine(z0,c) if k=='state' else combine(z0,c,scale(aux[k],trt))
        extra=combine(c,obs) if k=='state' else combine(c,obs,aux[k],(obs-aux[k]).abs())
        net=nn.Sequential(nn.Linear(dat.shape[1],64),nn.SiLU(),nn.Linear(64,32))
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        for i in range(150):
            sel=fit[torch.randint(len(fit),(192,))]
            loss=F.mse_loss(net(dat[sel]),z1[sel]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        err=z1-net(dat)
        assess(combine(z0,z1,err,err.abs(),extra),'random_'+k)
        assess(extra,'physical_'+k)
    for label,fn in [('external',f'both_{s}'),('local',f'equal_{s}_{day}')]:
        z0,z1=representations('results/ssl/'+fn+'.pt')
        for k in ('state','kumo','mlp'):
            extra=combine(c,obs) if k=='state' else combine(c,obs,aux[k],(obs-aux[k]).abs())
            assess(combine(z0,z1,extra),label+'_direct_'+k)
    ncontrols.append(res)
def sensitivity(day):
    # Outer test day not seen by the regressor. A diagnostic of the iteration cap only.
    ctx=dict(np.load('results/context/'+day+'.npz'))
    tr=ctx['tr'];te=ctx['idx'][Y[ctx['idx']]==0]
    data=a['u'].astype('float32');target=a['change'].astype('float32')
    for limit in (90,360):
        mlp=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,24),max_iter=limit,random_state=614))
        with warnings.catch_warnings(record=True) as ws:mlp.fit(data[tr],target[tr])
        pred=mlp.predict(data[te])
        resp.append(dict(day=day,limit=limit,updates=mlp[-1].n_iter_,warn=any(isinstance(w.message,ConvergenceWarning) for w in ws),mae=float(np.abs(pred-target[te]).mean()),mae_jetson=float(np.abs(ctx['mlp'][Y[ctx['idx']]==0]-target[te]).mean())))
days=np.unique(d)
for i,day in enumerate(days):
    aux=contextual(day);sensitivity(day)
    for s in (17,41,83):control(s,day,aux)
    print('controls',day,flush=True)
pd.DataFrame(ncontrols).to_csv(out/'negative_controls.csv',index=False)
pd.DataFrame(resp).to_csv(out/'iteration_check.csv',index=False)
for i,day in enumerate(days):
    cal=days[(i+1)%len(days)]
    aux=contextual(day,cal)
    for s in (17,41,83):
        now=time.time();audit(s,day,cal,aux)
        pd.DataFrame(trace).to_csv(out/'cpu_history.csv',index=False)
        print('trace',day,cal,s,time.time()-now,flush=True)
print('complete')
