exec(open('phan_tich.py').read().split("print('=== A.")[0])
import numpy as np
from collections import defaultdict
T=sorted({r['t'] for r in R})
print('theo dich n=32: T5 p1, T5 p.5, T5 LOO, nguon p1, ghep p1')
for t in T:
    q=[r for r in R if r['t']==t and r['n']==32]
    if q:print(f"{t:8s}",*[f'{np.mean(x):.1f}' for x in ([r['B','p1.0'][2] for r in q],[r['B','p0.5'][2] for r in q],[pick(r,'B',PV)[2] for r in q],[r[SRC[t]['old7'],'p1.0'][2] for r in q],[r[SRC[t]['old7'],'Jp1.0'][2] for r in q])])
for n in(16,32,64,128):
    for nm,S in(('tat ca',T),('cam xuc',[t for t in T if t in SENT]),('con lai',[t for t in T if t not in SENT])):
        a=[];b=[]
        for t in S:
            q=[r for r in R if r['t']==t and r['n']==n]
            if q:a.append(np.mean([pick(r,SRC[t]['old7'],PV)[2]-pick(r,'B',PV)[2] for r in q]));b.append(np.mean([r[SRC[t]['old7'],'Jp1.0'][2]-pick(r,'B',PV)[2] for r in q]))
        print(n,nm,'nguon LOO - T5 LOO',ci(a),'| ghep p1 - T5 LOO',ci(b))
# paired task-cluster bootstrap: predictor correlations
def sc(r,s):return (r[s,'s'][1]-r['Bs'][1],r[s,'s'][0]-r['Bs'][0],r['B','p1.0'][0]-r[s,'p1.0'][0])
for n,m in((32,32),(32,128)):
    g=defaultdict(list);x=defaultdict(list)
    for r in R:
        for s in srcs(r):
            if r['n']==m:g[r['t'],s].append(r[s,'p1.0'][2]-r['B','p1.0'][2])
            if r['n']==n:x[r['t'],s].append(sc(r,s))
    K=[k for k in x if k in g];o=[]
    for _ in range(1000):
        ts=rng.choice(T,len(T));kk=[k for t in ts for k in K if k[0]==t];rep=rng.integers(0,20);y=[np.mean(g[k]) for k in kk];o.append([sp([x[k][rep][j] for k in kk],y) for j in range(3)])
    o=np.array(o);print(n,m,'dKTA,dC5,LOO',np.percentile(o,[2.5,50,97.5],0).round(2).tolist(),'dKTA-LOO',np.percentile(o[:,0]-o[:,2],[2.5,97.5]).round(2))
