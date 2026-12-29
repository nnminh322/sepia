import pickle,numpy as np
from collections import defaultdict
R=pickle.load(open('tc.pkl','rb'));SENT={'imdb','yelp','amazon','sst2'};FAM=[{'mnli','cb','rte'},SENT,{'boolq','multirc'}]
rel=lambda a,b:any(a in f and b in f for f in FAM);rk=lambda v:np.argsort(np.argsort(v)).astype(float)
def sp(a,b):return np.corrcoef(rk(np.array(a)),rk(np.array(b)))[0,1]
PV=['p1.0','p0.5','p0.25','p0.0','rm1','rm3'];rng=np.random.default_rng(0)
def pick(r,a,vs):return r[a,min(vs,key=lambda v:r[a,v][0])]
def srcs(r):return sorted({k[0] for k in r if isinstance(k,tuple) and k[0]!='B'})
main=lambda r:[s for s in srcs(r) if not s.endswith('_s43')]
def ci(x):
    x=np.array(x);b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(4000)];return f'{x.mean():+.2f} [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}]'
SRC=__import__('json').load(open(__import__('sys').argv[1]+'/o4_readout/design.json'))['sources']
print('=== A. Do dung trung binh theo dich (nguon chinh old7), test tach biet')
for n in(16,32,64,128):
    acc=defaultdict(lambda:defaultdict(list))
    for r in R:
        if r['n']!=n:continue
        t=r['t'];s=SRC[t]['old7']
        for v in PV:acc['T5 '+v][t].append(r['B',v][2]);acc['LoRA '+v][t].append(r[s,v][2])
        acc['T5 chon LOO'][t].append(pick(r,'B',PV)[2]);acc['LoRA chon LOO'][t].append(pick(r,s,PV)[2])
        for v in('Jp1.0','Jp0.5'):acc['T5+LoRA '+v[1:]][t].append(r[s,v][2])
    T=sorted(acc['T5 p1.0']);M={k:{t:np.mean(a[t]) for t in T} for k,a in acc.items()}
    print(f'\nn={n}, {len(T)} dich');se=[t for t in T if t in SENT];ns=[t for t in T if t not in SENT]
    for k in M:print(f'{k:18s} tat ca {np.mean([M[k][t] for t in T]):.1f}  cam xuc {np.mean([M[k][t] for t in se]):.1f}  con lai {np.mean([M[k][t] for t in ns]):.1f}')
    for a,b in(('T5 p0.5','T5 p1.0'),('LoRA p1.0','T5 p1.0'),('LoRA p0.5','T5 p0.5'),('T5+LoRA p0.5','T5 p0.5')):
        for nm,S in(('tat ca',T),('cam xuc',se),('con lai',ns)):print(f'   {a} - {b} | {nm}: {ci([M[a][t]-M[b][t] for t in S])}')
print('\n=== B. Du bao tien cuu: tuong quan hang giua chi so (chi nhan support) va loi ich tren test; trung binh qua cac lan rut')
def score(r,s):
    b=r['B','p1.0'];q=r[s,'p1.0'];return {'dC5':r[s,'s'][0]-r['Bs'][0],'dKTA':r[s,'s'][1]-r['Bs'][1],'LOO mse':b[0]-q[0],'LOO acc':b[1]-q[1],'C5 nguon':r[s,'s'][0],'cung ho':float(rel(r['t'],s.split('_')[0]))}
G={}
for n in(16,32,64,128):
    g=defaultdict(list)
    for r in R:
        if r['n']==n:
            for s in srcs(r):g[r['t'],s].append(r[s,'p1.0'][2]-r['B','p1.0'][2])
    G[n]={k:np.mean(v) for k,v in g.items()}
def corr(n,m,filt,which=None):
    o=defaultdict(list)
    for rep in range(20):
        rows=[r for r in R if r['n']==n and r['rep']==rep]
        if not rows:continue
        X=defaultdict(list);y=[]
        for r in rows:
            for s in srcs(r):
                if (r['t'],s) in G[m] and filt(r['t'],s):
                    y.append(G[m][r['t'],s]);[X[k].append(v) for k,v in score(r,s).items()]
        for k in X:
            c=sp(X[k],y)
            if len(set(X[k]))>1:o[k].append(c)
    return {k:np.mean(v) for k,v in o.items()},len(y)
for nm,f in(('tat ca',lambda t,s:True),('ngoai cam xuc',lambda t,s:t not in SENT),('khac ho',lambda t,s:not rel(t,s.split('_')[0]))):
    for n,m in((16,16),(32,32),(64,64),(32,128),(64,128)):
        c,N=corr(n,m,f);print(f'{nm:14s} tu {n:3d} nhan -> loi ich o {m:3d} (N={N}):',' '.join(f'{k} {v:+.2f}' for k,v in c.items()))
print('\n=== C. Quyet dinh dung nguon hay T5, moi cap; do dung o ngan sach n')
for n in(16,32,64):
    o=defaultdict(lambda:defaultdict(list))
    for r in R:
        if r['n']!=n:continue
        for s in srcs(r):
            b=r['B','p1.0'][2];q=r[s,'p1.0'][2];z=score(r,s);t=r['t'];o['luon T5'][t].append(b);o['luon nguon'][t].append(q)
            for k in('dC5','dKTA','LOO mse','LOO acc'):o[k][t].append(q if z[k]>0 else b)
            o['cung ho'][t].append(q if z['cung ho'] else b);o['ghep T5+nguon'][t].append(r[s,'Jp1.0'][2]);o['tien tri tung cap'][t].append(q if G[n][t,s]>0 else b)
    print(n,' '.join(f'{k} {np.mean([np.mean(v) for v in a.values()]):.2f}' for k,a in o.items()))
