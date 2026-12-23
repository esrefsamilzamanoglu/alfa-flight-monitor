"""Render all plots from the recorded scores. Run from article/journal."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import numpy as np, pandas as pd,json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,FancyBboxPatch,Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import transforms
R=Path('../results'); A=Path('analysis');F=Path('manuscript/figures');F.mkdir(exist_ok=True,parents=True)
N,T,O,B,G,S,D,W='#102a40','#007b74','#bd4928','#35699e','#dea234','#526775','#d5e1e4','#ffffff'
mint='#61dcc3';amber='#ffb158'
mpl.rcParams.update({'font.size':7.4,'font.family':'DejaVu Sans','text.color':N,'axes.labelcolor':N,'axes.labelsize':7.5,'axes.edgecolor':D,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':S,'ytick.color':S,'xtick.labelsize':6.8,'ytick.labelsize':6.8,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2,'lines.linewidth':1.2,'legend.fontsize':7,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':260,'mathtext.fontset':'dejavusans'})
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),facecolor=fig.get_facecolor(),metadata={'Title':name})
    fig.savefig('build/'+name+'.png',dpi=178,facecolor=fig.get_facecolor())
    plt.close(fig)
def head(f,x,y,s,siz=8.1):
    f.text(x,y,s,weight='bold',fontsize=siz,ha='left',va='top')
def ax(f,pos):
    a=f.add_axes(pos);a.set_axisbelow(True);a.grid(axis='y',lw=.45,color=D);return a
def text(a,x,y,s,col=N,sz=7.5,weight=400,ha='left',**kwargs):
    a.text(x,y,s,color=col,size=sz,weight=700 if weight>=600 else 400,ha=ha,va='center',**kwargs)
def plane(a,x,y,angle,scale,color):
    p=np.array([[12,0],[3,-1.5],[-3,-9],[-5,-9],[-3,-1.5],[-9,-.8],[-12,-4.5],[-12,-.3],[-12,4.5],[-9,.8],[-3,1.5],[-5,9],[-3,9],[3,1.5]])
    t=transforms.Affine2D().scale(scale).rotate(angle).translate(x,y)+a.transData
    a.add_patch(Polygon(p,transform=t,zorder=12,facecolor=color,edgecolor=N,lw=.25))
tracks=json.loads(Path('../input/izler.json').read_text())
meta=pd.read_csv('../alfa/manifest.csv').set_index('sequence');events=pd.read_csv('../alfa/fault_intervals.csv')
def overview(a):
    a.set_facecolor(N);a.set_xticks([]);a.set_yticks([])
    for e in a.spines.values():e.set_visible(False)
    a.set_aspect('equal',adjustable='datalim')
    arr=np.vstack([np.array(v) for v in tracks.values()])
    a.set_xlim(arr[:,0].min()-50,arr[:,0].max()+50);a.set_ylim(arr[:,1].min()-18,arr[:,1].max()+18)
    for x in range(-700,710,200):a.axvline(x,color='#264459',lw=.4)
    for y in range(-500,510,200):a.axhline(y,color='#264459',lw=.4)
    for k,p in tracks.items():
        x,y=np.array(p).T;a.plot(x,y,color=mint,lw=.38,alpha=.5)
    for r in events.itertuples():
        p=np.array(tracks[r.sequence]);u,v=int(np.ceil(r.first_s*10)),int(np.floor(r.last_s*10))
        c=amber if r.channel=='engines' else '#ff785b'
        a.plot(*p[u:v+1].T,c=c,lw=.85,alpha=.91)
        if r.sequence.startswith(('2018-09-11-14-41-51','2018-07-18-15-53-31_1')):
            onset=p[u-1]+(r.first_s*10-u+1)*(p[u]-p[u-1])
            d=p[u+3]-onset;plane(a,*onset,np.arctan2(d[1],d[0]),3.8,W)
    a.plot(0,0,marker='o',mfc=N,mec=W,ms=3,mew=.5)
def ga():
    f=plt.figure(figsize=(3,1.52),facecolor=N)
    df=pd.read_csv(R/'responses.csv').join(pd.read_csv(R/'predictions.csv').groupby('row')[['onset','kumo']].mean(),on='row')
    q=df[df.seq.str.startswith('2018-09-11-14-41-51')];q=q[q.t.between(115,125)]
    b=f.add_axes([.053,.26,.532,.53]);b.set_facecolor(N);b.axis('off')
    b.plot(q.t,q.pitch_observed,color=W,lw=1.12)
    b.plot(q.t,q.pitch_kumo,color=mint,lw=1.12,ls='--')
    b.axvline(119,color=amber,lw=.8,ls=':')
    mark=q[q.t==119].iloc[0]
    b.scatter([119,119],[mark.pitch_observed,mark.pitch_kumo],s=13,color=[W,mint],ec=N,lw=.3,zorder=8)
    b.set_ylim(-28,12)
    b.plot([115,125],[0,0],lw=.33,color='#839da7',zorder=-1)
    b.text(115,-27,'−2.88 s',color='#c0d6e0',size=5.3)
    b.text(125,-27,'+7.12 s',ha='right',color='#c0d6e0',size=5.3)
    f.text(.038,.832,'Elevator fault   /   +1.12 s',color=W,fontsize=8.6,weight=700)
    for x,v,c,sz in [(.61,'8.91° measured',W,6.62),(.61,'2.28° forecast',mint,6.62),(.61,'0.023 score',amber,6.62)]:
        yy=.622 if c==W else .47 if c==mint else .319
        f.text(x,yy,v,color=c,size=sz,weight=700)
    f.text(.038,.081,'Pitch change over 0.5 s  ·  Kumo model',size=6.65,color='#c0d6e0')
    save(f,'Graphical_Abstract')
def cases():
    df=pd.read_csv(R/'responses.csv').join(pd.read_csv(R/'predictions.csv').groupby('row')[['onset','kumo','mlp']].mean(),on='row')
    f=plt.figure(figsize=(7.12,2.22))
    head(f,.005,.981,'(a)  ALFA flight paths');a=f.add_axes([.005,.228,.309,.64]);overview(a)
    a.plot([.05,.142],[.11,.11],color=W,lw=1.1,transform=a.transAxes,visible=False)
    a.figure.canvas.draw()
    x0,x1=a.get_xlim();y0,y1=a.get_ylim();xx=x0+(x1-x0)*.04;yy=y0+.08*(y1-y0)
    a.plot([xx,xx+100],[yy,yy],lw=1,c=W);text(a,xx+115,yy,'100 m',W,6)
    text(a,.97,.91,'N ↑',W,6.3,650,'right',transform=a.transAxes)
    for i,(k,c) in enumerate([('No fault flag',T),('Engine',G),('Surface',O)]):
        x=[.008,.138,.226][i];f.text(x,.12,'━',color=c,weight=700);f.text(x+.018,.12,k,size=6.2)
    f.text(.005,.031,'Positions relative to each start',c=S,fontsize=6.55)
    for j,(key,title) in enumerate([('2018-07-18-15-53-31_1','(b)  Engine cut'),('2018-09-11-14-41-51','(c)  Elevator fault')]):
        u=df[df.seq.str.startswith(key)];o=u.onset.iloc[0]
        u=u[u.t.between(o-5,o+9)].copy();t=u.t-o;left=.401+j*.307
        head(f,left-.018,.981,title)
        for n,y in enumerate([.567,.211]):
            b=ax(f,[left,y,.254,.29])
            b.axvspan(0,9,facecolor='#faf0e5',zorder=-2)
            b.axvline(0,color=O,ls=(0,(2,2)),lw=.75)
            if n==0:
                b.plot(t,u.pitch_observed,'o-',c=N,ms=2.2,lw=.99)
                b.plot(t,u.pitch_kumo,'--',c=O,lw=1.1)
                b.set_ylim(-22,14);b.set_yticks([-20,-10,0,10]);b.set_xticks([])
                if j==0:b.set_ylabel('Pitch Δ (°)',size=6.8)
            else:
                b.plot(t,u.kumo,'o-',c=O,lw=1,ms=2.35);b.plot(t,u.mlp,'--',c=T,lw=1.2)
                b.set_ylim(-.03,1.04);b.set_yticks([0,.5,1]);b.set_xticks([-4,0,4,8])
                if j==0:b.set_ylabel('Fault score',size=6.8)
            b.set_xlim(-5,9)
    f.text(.41,.030,'Seconds from first fault flag',size=6.65,color=S)
    f.text(.707,.03,'Kumo',size=6.75,color=O,weight=700);f.text(.777,.03,'MLP',size=6.75,color=T,weight=700);f.text(.844,.03,'Observed',size=6.75,weight=700)
    save(f,'Cases')
def flow():
    f=plt.figure(figsize=(7.12,2.13));a=f.add_axes([0,0,1,1]);a.set_xlim(0,512);a.set_ylim(0,153);a.axis('off')
    def connect(x,y,u,v,c=S):
        a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=.85,mutation_scale=7,shrinkA=0,shrinkB=0))
    for x,t,c in [(4,'A   Record',N),(173,'B   Predict at t − 0.5 s',T),(347,'C   Score at t',O)]:text(a,x,144,t,c,8,700)
    for i,(x,w,c,s) in enumerate([(4,327,'#def2ef','45 past samples'),(347,160,'#f9ebdf','5 observed samples')]):
        a.add_patch(Rectangle((x,104),w,29,color=c))
        text(a,x+5,127,s,N,6.8,650)
    z=np.loadtxt('../input/gyro_example.csv',dtype='float32');z=z/max(abs(z))
    for j,v in enumerate(z):
        x=10+7.18*j if j<45 else 361+(j-45)*32
        a.plot([x,x],[113,113+7*v],lw=2,color=T if j<45 else O)
    for i,(x,y,label1,label2,col) in enumerate([(4,72,'Command and state','28 values, including IMU',T),(4,31,'Inertial history','45 × 6, past block',N),(173,72,'Response model','Three angle changes',T),(173,31,'Shared encoder','32 past features',N),(347,72,'Measured response','Three angle changes',O),(347,31,'Shared encoder','32 new features',O)]):
        a.add_patch(FancyBboxPatch((x,y-13),145,26,boxstyle='round,pad=.1,rounding_size=2.5',facecolor='#f2f6f8',ec='none'))
        a.add_patch(Rectangle((x,y-12),2,24,facecolor=col))
        text(a,x+8,y+4,label1,col,7.65,650);text(a,x+8,y-5.6,label2,N,6.95)
    for y in [72,31]:connect(150,y,171,y)
    a.plot([334,334],[95,14],lw=.72,color='#a4b9c2',ls='--')
    text(a,4,96,'Available by the forecast origin',T,6.55,600)
    text(a,347,96,'Available at the decision',O,6.55,600)
    text(a,4,6,'Feature prediction uses the past block and context. The readout compares both blocks and their responses.',N,7.12,500)
    save(f,'Protocol')
def training():
    s=pd.read_csv(A/'original_history.csv')
    u=pd.read_csv(A/'cpu_summary.csv')
    f=plt.figure(figsize=(7.12,2.02))
    for i,(m,title) in enumerate([('mse','(a)  Latent MSE'),('reg','(b)  Regularizer'),('tcn','(c)  TCN loss'),('mlp','(d)  Predictor MSE')]):
        x=.059+.246*i;head(f,x-.036,.977,title,7.7)
        a=ax(f,[x,.303,.19,.53])
        if i<2:
            for src,c,ls in [('both',T,'-'),('equal',B,'--')]:
                p=s[s.source==src].groupby('step')[m]
                v=p.mean()
                a.fill_between(v.index,p.min(),p.max(),color=c,alpha=.13,lw=0)
                a.plot(v.index,v,color=c,ls=ls)
            a.set_xticks([0,360,720]);a.set_xlim(0,720)
            if i:a.set_yscale('log');a.set_ylim(1,50);a.set_yticks([2,5,10,30],['2','5','10','30']);a.minorticks_off()
            else:a.set_ylim(.075,.51);a.set_yticks([.1,.2,.3,.4,.5])
        else:
            p=u[u.model==m]
            for k,c,ls in [('train',N,'-'),('valid',O,'--')]:a.plot(p.step,p[k],color=c,ls=ls)
            a.set_xticks([0,120,240] if i==2 else [0,75,150]);a.set_xlim(0,p.step.max())
            a.set_yticks([.3,.45,.6,.75] if i==2 else [.3,.6,.9,1.2])
    for x,t,c in [(.017,'External',T),(.166,'ALFA',B),(.551,'Training',N),(.719,'Validation',O)]:
        f.add_artist(Line2D([x,x+.04],[.125,.125],color=c,ls='--' if c in (B,O) else '-',transform=f.transFigure))
        f.text(x+.05,.105,t,color=c,fontsize=7)
    f.text(.019,.025,'Original pretraining  /  update number',fontsize=6.5,c=S)
    f.text(.552,.025,'CPU refits  /  update number',fontsize=6.5,c=S)
    save(f,'Learning')
def matched():
    f=plt.figure(figsize=(7.12,2.2))
    tab=pd.read_csv(A/'matched_daily.csv')
    main=tab[tab.seed.isin([17,41,83])]
    k=main.groupby(['day','model']).ap.mean().unstack()
    head(f,.005,.979,'(a)  Same day, different encoder')
    head(f,.565,.979,'(b)  Random initialization across 20 seeds')
    a=ax(f,[.098,.209,.407,.612]);a.grid(False);a.grid(axis='x',color=D,lw=.5)
    for i,(d,row) in enumerate(k.iterrows()):
        keys=['external_mlp','local_mlp','random_mlp']
        xx=row[keys].values;yy=4-i
        a.plot([min(xx),max(xx)],[yy,yy],color='#9eb0bb',lw=1.25)
        for j,(c,s) in enumerate([(T,'o'),(B,'s'),(O,'D')]):a.scatter(xx[j],yy+(j-1)*.096,s=18,c=c,marker=s,edgecolors=W,lw=.45,zorder=3)
    a.set_yticks(range(4,-1,-1),['Jul 18','Jul 30','Sep 11','Oct 5','Oct 18']);a.set_xlim(.29,.86);a.set_xticks([.3,.4,.5,.6,.7,.8]);a.set_ylim(-.5,4.5)
    for x,c,name in [(.073,T,'External'),(.214,B,'ALFA'),(.324,O,'Random')]:f.text(x,.022,name,fontsize=7,weight='bold',c=c)
    a=ax(f,[.630,.209,.351,.612])
    rng=tab[tab.model=='random_mlp'].groupby('seed').ap.mean().sort_values()
    a.set_xlim(-1,20);a.set_ylim(.588,.658);a.set_xticks([0,9,19],['1','10','20']);a.set_yticks([.59,.61,.63,.65]);a.set_ylabel('Mean AP',labelpad=3)
    for i,(label,c,y) in enumerate([('External',T,k.external_mlp.mean()),('ALFA',B,k.local_mlp.mean())]):
        a.axhline(y,color=c,ls='--',lw=.8);text(a,19.6,y-.0032,label,c,6.4,600,'right')
    for i,(s,v) in enumerate(rng.items()):
        a.scatter(i,v,s=19,marker='D' if s in [17,41,83] else 'o',ec=O,fc=O if s in [17,41,83] else W,lw=.8,zorder=3)
    f.text(.675,.022,'Seed rank by mean AP',size=6.9,c=S)
    save(f,'Encoder')
def alarms():
    f=plt.figure(figsize=(7.12,2.48))
    df=pd.read_csv(R/'cal_events.csv')
    head(f,.005,.99,'(a)  First new alarm after onset')
    a=ax(f,[.079,.214,.408,.585]);a.set_xlim(0,22);a.set_ylim(0,37);a.set_yticks([0,9,18,27,36]);a.set_xticks([0,3,10,15,20]);a.set_ylabel('Events (out of 36)');a.set_xlabel('Seconds from onset',labelpad=3)
    a.axvspan(0,3,fc='#f6eddc');a.axvline(3,color=G,lw=.75)
    for k,c,ls in [('kumo',O,'-'),('mlp',T,'--'),('state',B,':')]:
        d=np.sort(df[(df.model==k)&df.delay.notna()].delay.values)
        a.step(np.r_[0,d,150],np.r_[0,np.arange(1,len(d)+1)/3,len(d)/3],where='post',c=c,ls=ls,lw=1.15)
    head(f,.55,.99,'(b)  Cost of a more permissive threshold')
    b=ax(f,[.626,.214,.348,.585]);b.set_ylabel('Events within 3 s',labelpad=1)
    m=pd.read_csv(A/'alarm_sweep.csv')
    for k,c,sym,ls in [('external_mlp',T,'s','--'),('random_mlp',O,'D','-')]:
        u=m[m.model==k]
        b.plot(u.FAh,u.early,c=c,marker=sym,ms=3.8,lw=1.08,ls=ls,mec=W,mew=.45)
        q=u[u['quantile']==.995];b.scatter(q.FAh,q.early,s=54,ec=c,lw=.8,fc='none')
    b.set_ylim(0,27);b.set_yticks(range(0,26,5));b.set_xlim(4,161);b.set_xticks([10,50,100,150]);b.set_xlabel('False alarms per negative hour',labelpad=3)
    for x,c,txt in [(.056,O,'Kumo'),(.165,T,'MLP'),(.253,B,'State'),(.587,T,'External + MLP'),(.795,O,'Random + MLP')]:f.text(x,.854,txt,fontsize=6.9,c=c,weight=700)
    save(f,'Alarms')
for fn in (ga,cases,flow,training,matched,alarms):fn()
