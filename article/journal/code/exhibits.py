"""Additional case and training figures, plus automatically generated LaTeX tables."""
from plots import *
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Patch
M=Path('manuscript')
def rows(name,lines):
    (M/(name+'.tex')).write_text('\n'.join(lines)+'\n')
def row(*fields):
    return ' & '.join(map(str,fields))+'  '+chr(92)*2
def calshift():
    sc=pd.read_csv(R/'cal_oof.csv');ev=pd.read_csv(R/'cal_events.csv')
    th=sc.groupby(['day','seed']).cut_kumo.first().unstack()
    tail=sc[sc.y==0].groupby(['day','seed']).kumo.quantile(.995).unstack()
    fa=ev[ev.model=='kumo'].groupby(['day','seed']).false.sum().unstack().mean(axis=1)
    nn=sc[sc.seed==17].groupby('day').y.apply(lambda y:(y==0).sum())
    f=plt.figure(figsize=(3.49,1.88))
    a=f.add_axes([.207,.246,.537,.566]);a.set_xlim(.48,1);a.set_ylim(-.6,4.6)
    a.grid(axis='x',color=D,lw=.42);a.set_axisbelow(True);a.set_xticks([.5,.6,.7,.8,.9,1]);a.set_yticks([4,3,2,1,0],['Jul 18','Jul 30','Sep 11','Oct 5','Oct 18'])
    for i,d in enumerate(th.index):
        y=4-i
        if i==3:a.axhspan(y-.49,y+.49,fc='#fbeddc',zorder=-5)
        for j,seed in enumerate([17,41,83]):
            z=y+.19*(j-1)
            a.plot([th.loc[d,seed],tail.loc[d,seed]],[z,z],lw=.75,c='#8ba2ad')
            a.scatter([th.loc[d,seed]],[z],c=T,s=9,zorder=3)
            a.scatter([tail.loc[d,seed]],[z],c=O,s=8,marker='s',zorder=3)
        text(a,1.094,y,str(nn[d]),S,7,400,'right',clip_on=False)
        text(a,1.226,y,f'{fa[d]:.1f}',O if i==3 else N,7,700,'right',clip_on=False)
    f.text(.01,.912,'● Calibration threshold',color=T,size=6.8,weight=700)
    f.text(.49,.912,'■ Test percentile',color=O,size=6.8,weight=700)
    f.text(.77,.827,'Neg. s',color=S,size=6.35)
    f.text(.907,.827,'False',color=S,size=6.35)
    a.set_xlabel('Score at the 99.5th percentile',fontsize=7.1)
    save(f,'Calibration')
def diag():
    h=pd.read_csv(A/'original_history.csv')
    f=plt.figure(figsize=(6.95,3.58))
    for i,(k,tt) in enumerate([('objective','Joint objective'),('sd','Target spread'),('mse','Prediction error'),('reg','Distribution penalty')]):
        x=.069+(i%2)*.50;y=.611-(i//2)*.421
        ax1=ax(f,[x,y,.404,.288])
        head(f,x-.01,y+.346,tt,8.4)
        if k in ['objective','reg']:ax1.set_yscale('log')
        for j,(g,c,ls,l) in enumerate([('both',T,'-','Pooled external'),('logs',O,'--','ArduLogs'),('equal',B,'-','ALFA, 720'),('alfa','#895096',':','ALFA, 240')]):
            u=h[h.source==g].groupby('step')[k]
            a=u.mean()
            ax1.plot(a.index,a.values,color=c,ls=ls,lw=1.17,marker='o' if g=='alfa' else None,ms=1.6)
            if i==0:f.add_artist(Line2D([.039+j*.245,.075+j*.245],[.04,.04],transform=f.transFigure,color=c,ls=ls));f.text(.085+j*.245,.031,l,size=7.6,color=c)
        ax1.set_xticks([0,120,240,360,480,600,720]);ax1.set_xlim(0,720)
        if k=='reg':ax1.set_yticks([2,5,10,20,40],['2','5','10','20','40']);ax1.minorticks_off()
        if k=='objective':ax1.set_yticks([.4,.6,1,2,4],['0.4','0.6','1','2','4']);ax1.minorticks_off()
        if i>=2:ax1.set_xlabel('Optimizer update',size=6.8,labelpad=1)
    save(f,'Pretraining')
    h=pd.read_csv(A/'cpu_history.csv')
    f=plt.figure(figsize=(6.9,3.55))
    for i,(k,tt) in enumerate([('lstm','LSTM'),('tcn','Supervised TCN'),('state','State'),('kumo','Kumo context'),('mlp','MLP context')]):
        x=(.077+i*.46) if i<2 else .077+(i-2)*.328;y=.593 if i<2 else .156
        g=ax(f,[x,y,.371 if i<2 else .239,.282])
        head(f,x-.004,y+.351,tt,8.5)
        for v,c,ls in [('train',T,'-'),('valid',O,'--')]:
            b=h[h.model==k].groupby('step')[v]
            z=b.mean()
            g.plot(z.index,z,color=c,ls=ls,lw=1.28)
            g.fill_between(z.index,b.quantile(.25),b.quantile(.75),color=c,alpha=.16,lw=0)
        if i==0:g.set_ylabel('Cross-entropy')
        if i==2:g.set_ylabel('Latent MSE')
        g.set_xlim(0,240 if i<2 else 150)
        g.set_xticks([0,60,120,180,240] if i<2 else [0,50,100,150])
        if i<2:g.set_ylim(.23,.86)
        else:g.set_ylim(.2,1.28)
    f.text(.248,.025,'Training',color=T,weight=700);f.text(.4,.025,'Validation',color=O,weight=700)
    f.text(.61,.025,'Update number',color=S)
    save(f,'Refits')
def atlas():
    p=pd.read_csv(R/'predictions.csv').groupby('row').agg({'sequence':'first','t':'first','onset':'first','y':'first','state':'mean','mlp':'mean','kumo':'mean'})
    f=plt.figure(figsize=(6.95,5.65))
    seq=meta.reset_index().query("family!='healthy'").sort_values(['family','day','sequence'])
    gradient=LinearSegmentedColormap.from_list('ice',['#f2f7f6','#bbdfda','#53ada6','#046f76','#0d2d48'])
    j=0;last='';ordinate=[]
    for i,r in enumerate(seq.itertuples()):
        group=r.family+r.day
        if group!=last:j+=.60;last=group
        ordinate.append(j);j+=1
    for k,(v,t) in enumerate([('state','State'),('mlp','MLP forecast'),('kumo','Kumo forecast')]):
        a=f.add_axes([.169+k*.276,.111,.26,.790]);a.set_xlim(-6.5,10.5);a.set_ylim(j+.16,-.15)
        a.set_yticks([]);a.set_xticks([-6,-3,0,3,6,9]);a.xaxis.tick_top()
        a.set_title(t,size=8.7,color=N,weight='bold')
        for spine in a.spines.values():spine.set_visible(False)
        for i,r in enumerate(seq.itertuples()):
            w=p[p.sequence==r.sequence]
            zero=w[w.y==1].t.min();s=w.set_index('t')[v]
            for it in range(-6,11):
                val=s.get(it+zero,np.nan)
                a.add_patch(Rectangle((it-.48,ordinate[i]-.46),.965,.92,fc=gradient(val) if np.isfinite(val) else '#fff',ec='none'))
                if not np.isfinite(val):a.plot([it-.3,it+.3],[ordinate[i]+.32,ordinate[i]-.32],lw=.42,c='#b1bfca')
            if k==0:
                text(a,-7.3,ordinate[i],('E' if i<23 else 'S')+f'{(i+1 if i<23 else i-22):02}',N,6,550,'right',clip_on=False)
                if i==0 or seq.iloc[i-1].day!=r.day or i==23:
                    text(a,-12.1,ordinate[i],pd.to_datetime(r.day).strftime('%b %-d'),S,6.7,600,'right',clip_on=False)
        a.axvline(-.5,lw=.85,color=O)
    b=f.add_axes([.171,.069,.244,.016]);b.imshow(np.linspace(0,1,256).reshape(1,-1),aspect='auto',cmap=gradient);b.set_axis_off()
    f.text(.149,.067,'0',size=7);f.text(.424,.067,'1',size=7);f.text(.454,.067,'Mean fault score',size=7)
    f.text(.707,.067,'|  First positive tick',c=O,size=7)
    f.text(.168,.019,'Columns show seconds relative to the first positive decision. A slash denotes an unscored tick.',color=S,size=6.9)
    save(f,'EventAtlas')
    ix=seq[['sequence','day','family','onset_s']].copy()
    ix.insert(0,'label',['E%02d'%(i+1) if i<23 else 'S%02d'%(i-22) for i in range(36)])
    ix.to_csv(A/'event_index.csv',index=False)
def tabulate():
    base=pd.read_csv(A/'orin_aggregate.csv').set_index('model')
    names=['LSTM','TCN','Linear readout','No context','History spread','State','Ridge','MLP','CatBoost','Kumo','Row projection','Late fusion','State','Ridge','MLP','CatBoost','Kumo','No context','Kumo','No context','Kumo','No context','State','Ridge','MLP','CatBoost','Kumo']
    groups={0:'Supervised inertial baselines',2:'Pooled external encoder',12:'Physical readout without a temporal branch',17:'ArduLogs encoder',19:'ALFA encoder, 240 updates',21:'ALFA encoder, 720 updates'}
    ll=[]
    for i,k in enumerate('lstm tcn linear plain history state ridge mlp cat kumo embed late phys_state phys_ridge phys_mlp phys_cat response logs_plain logs_kumo alfa_plain alfa_kumo equal_plain equal_state equal_ridge equal_mlp equal_cat equal_kumo'.split()):
        r=base.loc[k]
        if i in groups:ll.append(r'\multicolumn{9}{l}{\color{pine}\bfseries '+groups[i]+r'}\\')
        ll.append(row(names[i],*[f'{v:.3f}' for v in r.iloc[3:]],r'\textbf{'+f'{r.AP:.4f}'+'}',f'{r.ROC:.3f}',f'{r.seedSD:.4f}' if r.seedSD>0 else '---'))
    rows('FullRank',ll)
    a=pd.read_csv(A/'matched_aggregate.csv').set_index('model')
    ll=[]
    for k,lab in [('physical','Physical only'),('external_direct','External, direct'),('external','External, full'),('local_direct','ALFA, direct'),('local','ALFA, full'),('random_direct','Random, direct'),('random','Random, full')]:
        ll.append(row(lab,*[f'{a.loc[k+"_"+c,m]:.4f}' for m in ('mean','roc') for c in ('state','mlp','kumo')]))
    rows('ControlTable',ll)
    a=pd.read_csv(A/'alarm_sweep.csv')
    ll=[]
    for key,name in [('external_mlp','External'),('random_mlp','Random')]:
        for _,r in a[a.model==key].iterrows():
            ll.append(row(name,f"{r['quantile']*100:.1f}",*[f'{r[k]:.2f}' for k in ('hits','early','strict','false','FAh')]))
    rows('SweepTable',ll)
    a=pd.read_csv(R/'cal_metrics.csv').set_index('model')
    ll=[]
    for k,name in [('linear','Linear'),('plain','No context'),('state','State'),('ridge','Ridge'),('cat','CatBoost'),('mlp','MLP'),('kumo','Kumo'),('late','Late fusion'),('response','Kumo, physical')]:
        ll.append(row(name,*[f'{a.loc[k,l]:.2f}' for l in ['hits','early','strict','engine','surface','FA_h','delay_hit']]))
    rows('AlarmTable',ll)
for fn in (calshift,diag,atlas,tabulate):fn()
