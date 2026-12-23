"""Recreate Task 15D figures from the scored ledgers only."""
import os
from scripts.report15d import BASE,REPORT,SEEDS,FAMILIES,weights
os.environ['MPLCONFIGDIR'] = str(BASE/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix

OUT = REPORT/'task15d_figures'
DATA = BASE/'test'
COLORS = ['#096884','#bb5425','#6956ac']
F = ['Hourly','Event-driven']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#99a8b3','axes.labelcolor':'#203748','text.color':'#172e42',
    'axes.titleweight':'bold','svg.fonttype':'none','svg.hashsalt':'dhstgn','axes.axisbelow':True})


def save(fig,name,title,detail):
    fig.suptitle(title,x=.055,y=.975,ha='left',fontsize=16,weight='bold')
    fig.text(.055,.91,detail,fontsize=10,color='#42546b')
    fig.tight_layout(rect=[.02,.015,.985,.875],pad=1.5)
    for typ in ['svg','png']:
        fig.savefig(OUT/(name+'.'+typ),dpi=240,metadata={'Date':None} if typ=='svg' else None)
    plt.close(fig)


def axes(n=2):
    return plt.subplots(1,n,figsize=(12,5.7),squeeze=False)[0:2]


def main():
    OUT.mkdir(exist_ok=True)
    tr = [pd.read_parquet(DATA/f'train{s}.parquet') for s in SEEDS]
    st = [pd.read_parquet(DATA/f'station{s}.parquet') for s in SEEDS]
    tm = pd.read_parquet(DATA/'timing.parquet')
    paired = [[a[a.family==f] for a in tr] for f in FAMILIES]
    metrics = pd.read_csv(REPORT/'task15d_metrics.csv').set_index(['stratum','metric'])
    def values(key,m):
        return metrics.loc[(key,m),[str(s) for s in SEEDS]].to_numpy(dtype=float)
    counts = '  ·  '.join(f'{name} {len(b[0]):,} issues / {b[0].visit.nunique():,} visits' for name,b in zip(F,paired))
    fig,panels = plt.subplots(2,3,figsize=(12,8))
    for j,group in enumerate(paired):
        for ax,s,b in zip(panels[j],SEEDS,group):
            u,v = np.log1p(b.y),np.log1p(b['mean'])
            hi = max(u.max(),v.max())
            ax.hexbin(u,v,gridsize=46,mincnt=1,bins='log',cmap='viridis',linewidths=.1)
            ticks = [x for x in (0,5,30,180,1440,5000) if np.log1p(x)<hi+.1]
            ax.plot([0,hi],[0,hi],color='#c64e34',ls='--',lw=1)
            ax.set(xticks=np.log1p(ticks),xticklabels=ticks,yticks=np.log1p(ticks),yticklabels=ticks,
                   title=f'{F[j]}  /  {s}',xlabel='Reported delay (min)',ylabel='Predicted mean (min)')
    save(fig,'01_observed','Arrival delay  /  reported versus predicted',
         counts+'\nLog(1 + minutes) axes. Yellow indicates denser bins within each panel. Dashed line shows equality.')
    for signed in (False,True):
        fig,p=axes()
        for j,ax in enumerate(p[0]):
            for b,s,c in zip(paired[j],SEEDS,COLORS):
                x = b.error.values if signed else abs(b.error.values)
                edges = np.linspace(-120 if signed else 0,120,81)
                freq = np.histogram(x,edges)[0]/len(x)
                ax.stairs(freq*100,edges,label=f'{s}  ·  {100*(1-freq.sum()):.1f}% outside',color=c,lw=1.7)
            ax.set(title=F[j],ylabel='Issues per bin (%)',xlabel=('Predicted minus reported' if signed else 'Absolute error')+' (min)')
            ax.legend(frameon=False)
            ax.grid(axis='y',alpha=.22)
        save(fig,'03_residual' if signed else '02_error','Arrival residuals' if signed else 'Absolute arrival errors',counts)
    fig,p=axes()
    for ax,m in zip(p[0],['mean_mae','mean_rmse']):
        for i,(s,c) in enumerate(zip(SEEDS,COLORS)):
            ax.plot([1,2,3],[values(f'station/actual/H{h}',m)[i] for h in (1,2,3)],'o-',color=c,label=str(s))
        ax.set(xticks=[1,2,3],xlabel='Station horizon (hour)',ylabel=m[5:].upper()+' (min)')
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    actual = st[0][st[0]['view']=='actual']
    save(fig,'04_station','Actual-hour station targets  /  predictive mean',
         'Eligible station-hour rows   '+'  ·  '.join(f'H{h}  {n:,}' for h,n in actual.horizon.value_counts().sort_index().items()))
    fig,p=axes(1)
    ax=p[0,0]
    keys = ['arrival/'+f+'/visit' for f in FAMILIES]+[f'station/actual/H{h}' for h in (1,2,3)]+['composite']
    for i,(s,c) in enumerate(zip(SEEDS,COLORS)):
        ax.bar(np.arange(6)+(i-1)*.23,[values(k,'mae' if k=='composite' else 'mean_mae')[i] for k in keys],
               width=.22,color=c,label=str(s))
    ax.set(xticks=np.arange(6),xticklabels=F+['Station H1','Station H2','Station H3','Composite'],ylabel='MAE (min)')
    ax.legend(ncol=3,frameon=False)
    save(fig,'05_seeds','Selected checkpoints  /  held-out mean absolute error',counts+f'  ·  Station {len(actual):,} rows')
    fig,panels=plt.subplots(3,1,figsize=(12,8))
    for ax,s,c,b in zip(panels,SEEDS,COLORS,paired[0]):
        b=b.sort_values('sample').iloc[np.linspace(0,len(b)-1,80,dtype=int)]
        x=np.arange(len(b))
        ax.vlines(x,b.lower,b.upper,color=c,alpha=.58,lw=2,label='Central 90%')
        ax.scatter(x,b['median'],s=10,c=c,label='Median')
        ax.scatter(x,b.y,s=12,c='#151922',marker='x',label='Reported')
        ax.set(ylabel=f'{s}  /  min',yscale='symlog',ylim=(0,None))
        ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1,.5),fontsize=9)
    panels[-1].set_xlabel('Sample position in identifier order')
    save(fig,'06_intervals','Reported-scale arrival intervals','80 evenly spaced hourly issues by sample ID, identical across seeds. Symmetric log scale near zero.')
    fig,p=axes()
    for j,ax in enumerate(p[0]):
        for b,s,c in zip(paired[j],SEEDS,COLORS):
            edges=[0,1,30,60,180,np.inf]
            groups=np.digitize(b.y,edges)-1
            ax.plot(range(5),[100*t.covered.mean() if len(t) else np.nan for t in [b[groups==k] for k in range(5)]],
                    'o-',label=str(s),color=c)
        ax.axhline(90,color='#607080',ls='--',label='Nominal 90%')
        ax.set(xticks=range(5),xticklabels=['0','1–29','30–59','60–179','≥180'],ylim=(0,105),
               xlabel='Reported delay (min)',ylabel='Issues covered (%)',title=F[j])
        ax.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,'07_coverage','Central 90% interval coverage by delay severity',counts)
    fig,p=plt.subplots(2,3,figsize=(12,8))
    for j,group in enumerate(paired):
        for ax,s,b in zip(p[j],SEEDS,group):
            cm=confusion_matrix(b.y>=60,b.prob>=.5,labels=[False,True])
            ax.imshow(np.log1p(cm),cmap='Blues',vmin=0)
            for (r,k),v in np.ndenumerate(cm):
                ax.text(k,r,f'{v:,}',ha='center',va='center',color='white' if np.log1p(v)>.6*np.log1p(cm.max()) else 'black')
            ax.set(title=f'{F[j]}  /  {s}',xticks=[0,1],yticks=[0,1],xticklabels=['<60','≥60'],yticklabels=['<60','≥60'],
                   xlabel='Predicted class (min)',ylabel='Reported class (min)')
    save(fig,'08_confusion','Severe-delay head  /  confusion matrices',counts+'\nIssue counts at probability ≥ 0.50. Darker cells show higher counts within each panel.')
    fig,p=plt.subplots(2,2,figsize=(12,9))
    for j,group in enumerate(paired):
        for b,s,c in zip(group,SEEDS,COLORS):
            w=weights(b.visit.values)
            y=b.y.values>=60
            for k,(x,z) in enumerate([roc_curve(y,b.prob,sample_weight=w)[:2],
                                       precision_recall_curve(y,b.prob,sample_weight=w)[:2][::-1]]):
                ix=np.unique(np.linspace(0,len(x)-1,min(3000,len(x)),dtype=int))
                p[j,k].plot(x[ix],z[ix],label=str(s),color=c,lw=1.45)
        p[j,0].plot([0,1],[0,1],ls='--',color='gray')
        p[j,1].axhline(np.average(y,weights=w),ls='--',color='gray')
        for k,ax in enumerate(p[j]):
            ax.set(xlim=(0,1),ylim=(0,1.02),xlabel=['False positive rate','Recall'][k],
                   ylabel=['True positive rate','Precision'][k],title=F[j]+['  /  ROC','  /  Precision–recall'][k])
            ax.legend(frameon=False)
    save(fig,'09_roc_pr','Severe-delay head  /  visit-weighted ranking',counts+'\nDashed references show chance ROC and prevalence. Curves thinned only for display.')
    fig,p=axes()
    rel=pd.read_csv(REPORT/'task15d_reliability.csv')
    for j,ax in enumerate(p[0]):
        for s,c in zip(SEEDS,COLORS):
            for source,mark in [('prob','o-'),('derived','x--')]:
                b=rel[(rel.seed==s)&(rel.family==FAMILIES[j])&(rel.unit=='visit')&(rel.source==source)&(rel.mass>0)]
                ax.plot(b.expected/b.mass,b.positive/b.mass,mark,color=c,label=f'{s} '+('head' if source=='prob' else 'derived'),lw=1.3)
        ax.plot([0,1],[0,1],':',c='black')
        ax.set(title=F[j],xlabel='Mean forecast probability',ylabel='Observed severe fraction',xlim=(0,1),ylim=(0,1))
        ax.legend(frameon=False,fontsize=8)
    save(fig,'10_reliability','Severe-delay reliability  /  ten visit-weighted bins',counts)
    fig,p=axes()
    for ax,key,label in zip(p[0],['abs_mean_difference','abs_log_variance_difference'],['Absolute mean gap (min)','Absolute log(1 + variance) gap']):
        for i,(s,c) in enumerate(zip(SEEDS,COLORS)):
            ax.plot([1,2,3],[values(f'hierarchy/actual/H{h}/complete',key)[i] for h in (1,2,3)],'o-',label=str(s),color=c)
        ax.set(xticks=[1,2,3],xlabel='Station horizon (hour)',ylabel=label)
        ax.legend(frameon=False)
    save(fig,'11_hierarchy','Train-to-station consistency  /  complete actual-hour cohorts',
         '  ·  '.join(f'H{h}  {n:,} groups' for h,n in actual[actual.status=='complete'].horizon.value_counts().sort_index().items()))
    fig,p=axes()
    for ax,key,title in zip(p[0],['model','end_to_end'],['Model only','End to end']):
        for i,(s,c) in enumerate(zip(SEEDS,COLORS)):
            b=tm[tm.seed==s]
            for j,f in enumerate(FAMILIES):
                med,tail=np.percentile(b.loc[b.family==f,key]*1000,[50,95])
                x=j+(i-1)*.2
                ax.bar(x,med,width=.18,label=str(s) if not j else None,color=c)
                ax.plot([x,x],[med,tail],c=c)
                ax.scatter(x,tail,marker='_',color=c)
        ax.set(xticks=[0,1],xticklabels=F,title=title,ylabel='Latency per graph (ms)')
        ax.legend(frameon=False)
    save(fig,'12_latency','Quadro P5000  /  synchronized latency',
         '112 hourly and 6,720 event graphs per seed. Bars show medians and whiskers extend to P95.')


if __name__=='__main__':
    main()
