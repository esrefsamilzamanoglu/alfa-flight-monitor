"""CPU controls for encoder initialization and validation-day alarm audit.
Inputs and split indices are identical to the original experiment. Run from article/."""
import sys,warnings
warnings.filterwarnings('ignore',category=FutureWarning)
sys.path.insert(0,'src')
from evaluate import *
assert dev=='cpu'
out=Path('journal/analysis')
nom=(Y==0)&(np.isnan(a['onset'])|(a['t']<a['onset']-1))
days=np.unique(d)
modes=['state','mlp','kumo']
mainseeds=[17,41,83]
def represent(source,s,day):
    if source=='random':
        seed_all(s);enc=Encoder().eval()
        with torch.no_grad():return [torch.cat([enc(p) for p in part.split(512)]) for part in (x[:,:45],x[:,45:])]
    file=f'both_{s}' if source=='external' else f'equal_{s}_{day}'
    return representations('results/ssl/'+file+'.pt')
def fit_score(ft,tr,ix):
    z=ft.detach().numpy().astype('float64')
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=800,solver='lbfgs'))
    return m.fit(z[tr],Y[tr]).predict_proba(z[ix])[:,1]
def inputs(k,c,aux,trt):
    if k=='state':return c,combine(c,obs)
    fc=aux[k]
    return combine(c,scale(fc,trt)),combine(c,obs,fc,(obs-fc).abs())
def learn(s,fit,z0,z1,ct):
    seed_all(s)
    dat=combine(z0,ct)
    net=nn.Sequential(nn.Linear(dat.shape[1],64),nn.SiLU(),nn.Linear(64,32))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(150):
        sel=fit[torch.randint(len(fit),(192,))]
        loss=F.mse_loss(net(dat[sel]),z1[sel]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():return z1-net(dat)
def run(calibrate):
    records=[]
    for j,day in enumerate(days):
        cal=days[(j+1)%5] if calibrate else None
        te=d==day
        tr=(~te)&(d!=cal) if calibrate else ~te
        ix=~tr;trt=tensor(tr)>0
        aux=contextual(day,cal); c=scale(u,trt)
        fit=torch.where(tensor(tr&nom)>0)[0]
        assert not np.isin(a['seq'][tr],a['seq'][ix]).any()
        seeds=mainseeds if calibrate else mainseeds+list(range(101,118))
        data={k:inputs(k,c,aux,trt) for k in modes}
        for s in seeds:
            rec=pd.DataFrame(dict(row=a['row'][ix],seed=s,day=d[ix],t=a['t'][ix],onset=a['onset'][ix],y=Y[ix],seq=a['seq'][ix],test_day=day))
            sources=['random']
            if s in mainseeds:sources+=['external'] if calibrate else ['external','local']
            for source in sources:
                z0,z1=represent(source,s,day)
                for k in modes:
                    if s not in mainseeds and k!='mlp':continue
                    ctx,extra=data[k];err=learn(s,fit,z0,z1,ctx)
                    rec[source+'_'+k]=fit_score(combine(z0,z1,err,err.abs(),extra),tr,ix)
                    if s in mainseeds:
                        rec[source+'_direct_'+k]=fit_score(combine(z0,z1,extra),tr,ix)
                        if source=='random':rec['physical_'+k]=fit_score(extra,tr,ix)
            records.append(rec)
        print('alarm' if calibrate else 'rank',day,flush=True)
    df=pd.concat(records,ignore_index=True)
    df.to_csv(out/('matched_cal.csv.gz' if calibrate else 'matched_rank.csv.gz'),index=False,float_format='%.10g')
run(True)
run(False)
print('complete')
