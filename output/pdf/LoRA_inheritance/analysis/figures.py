"""Generate vector figures and LaTeX tables from aggregate data alone."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
out=D.parent
def load(stem):
    with open(D/(stem+'.csv')) as f: return list(csv.DictReader(f))
cs,fits,ws,es=map(load,['contrasts','fits','warm','warm_effects'])
targets=['yelp','amazon','rte','cb']
names=['IMDb → Yelp','Yelp → Amazon','MNLI → RTE','MNLI → CB']
labs=['Yelp','Amazon','RTE','CB']
mpl.rcParams.update({'font.size':8.4,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#172830',
    'xtick.color':'#35454c','ytick.color':'#35454c','axes.titleweight':'bold'})
teal='#00697b';brick='#b44e23'
def effect(t,n,k,y='acc_gain'):
    return next(c for c in cs if c['task']==t and int(c['n'])==n and c['vs']==k and c['outcome']==y)
def plot(lang,study):
    fig,axs=plt.subplots(1,4,sharey=True,figsize=(6.84,2.18 if study==1 else 2.35))
    fig.subplots_adjust(left=.063,right=.995,bottom=.185,top=.731,wspace=.10)
    for i,(ax,t) in enumerate(zip(axs,targets)):
        ax.set_title(names[i],fontsize=8.7,pad=6)
        ax.tick_params(length=0,labelsize=8,pad=2.5)
        xs=[32,64,128] if study==1 else [16,32,64,128]
        ax.set_xticks(range(len(xs)),xs)
        ax.set_xlim(-.47,len(xs)-.53)
        ax.set_ylim(*((-10,15.5) if study==1 else (-26,37)))
        ax.set_yticks(range(-10,16,5) if study==1 else range(-20,31,10))
        ax.grid(axis='y',lw=.5,color='#d7dfe2',zorder=0)
        ax.axhline(0,color='#607680',lw=.9,zorder=1)
        if study==1:
            for off,k,col,mark in [(-.115,'label',teal,'o'),(.115,'label+P',brick,'D')]:
                c=[effect(t,n,k) for n in xs]
                m,l,h=[np.array([float(r[a]) for r in c]) for a in ['mean','lo','hi']]
                ax.errorbar(np.arange(len(xs))+off,m,yerr=(m-l,h-m),color=col,fmt=mark,markersize=4,
                     markeredgewidth=.8,capsize=2.3,zorder=3,elinewidth=1.)
        else:
            c=sorted([r for r in ws if r['t']==t and r['scope']=='common'],key=lambda r:int(r['n']))
            for k,col,mark in [('I',teal,'o'),('H',brick,'D')]:
                z=[float(r['gain_acc_'+k]) for r in c]
                ax.plot(range(4),z,color=col,lw=1.25,marker=mark,ms=4.2,linestyle='-' if k=='I' else '--')
        ax.set_axisbelow(True)
    if lang=='en':
        labels=['Gain over source readout','Gain over permuted adapter'] if study==1 else ['Warm start vs. independent','Warm start vs. frozen + head']
        label='Labeled target examples'
    else:
        labels=['So với bộ đọc nguồn','So với LoRA xáo nhãn'] if study==1 else ['So với LoRA độc lập','So với LoRA cố định có bộ đọc mới']
        label='Số mẫu có nhãn của tác vụ đích'
    handles=[Line2D([0],[0],color=c,marker=m,lw=1.1,markersize=4.5,ls=l if study==2 else 'None') for c,m,l in [(teal,'o','-'),(brick,'D','--')]]
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=2,columnspacing=2.0,handletextpad=.5,fontsize=8.0)
    fig.text(.52,.014,label,va='bottom',ha='center',fontsize=8)
    fig.savefig(out/('fig%d_%s.pdf'%(study,lang)))
    plt.close(fig)
def fmt(x):x=round(float(x),10);return f'{x:.2f}'
def plus(x):return '$'+f'{x:+.2f}'+'$'
def ci(r):return '$['+fmt(float(r['lo']))+', '+fmt(float(r['hi']))+']$'
def row(c):return ' & '.join(c)+r' \\'
def tex(name,lines): (out/(name+'.tex')).write_text('\n'.join(lines)+'\n')
rows=[];wrows=[];sumrows=[]
for i,t in enumerate(targets):
    for n in [32,64,128]:
        z=effect(t,n,'label');v=effect(t,n,'label+P');sq=effect(t,n,'label','squared_error_drop')
        res=[np.mean([float(r['acc']) for r in fits if r['task']==t and int(r['n'])==n and r['model']==k]) for k in ['T5','label','S','label+P','label+S']]
        assert abs(res[4]-res[1]-float(z['mean']))<1e-7
        rows.append(row([labs[i] if n==32 else '',str(n)]+[fmt(x) for x in res]+[plus(float(z['mean'])),ci(z),plus(float(v['mean'])),f"{float(sq['mean']):.3f}"]))
    if i!=3: rows.append(r'\addlinespace[3pt]')
    w=next(u for u in ws if u['t']==t and u['scope']=='full')
    eff=[next(u for u in es if u['t']==t and u['scope']=='full' and u['metric']=='acc' and u['vs']==k) for k in ('I','H')]
    wrows.append(row([labs[i]]+[fmt(float(w[k+'_acc'])) for k in ('I','D','H','W')]+[plus(float(eff[0]['mean'])),ci(eff[0]),plus(float(eff[1]['mean'])),ci(eff[1])]))
    sumrows.append(row([labs[i]]+[f"{float(w[x+'_nll']):.3f}" for x in ('I','D','H','W')]+['$%+.3f$'%float(w['min_nll'])]))
tex('frozen_rows',rows);tex('warm_rows',wrows);tex('nll_rows',sumrows)
for lang in ('en','vi'):
    for study in (1,2):plot(lang,study)
shift=load('shift')
shiftrows=[]
for t,l in zip(targets,labs):
    a,b,c=[np.mean([float(r[k]) for r in shift if r['t']==t]) for k in ['pre_linear','unchanged_linear','post_linear']]
    shiftrows.append(row([l,fmt(a),fmt(b),fmt(c),plus(c-a)]))
tex('shift_rows',shiftrows)
