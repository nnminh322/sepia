import os,sys,json,csv,random,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve,cholesky,solve_triangular,eigh
Z=Path(os.environ['AGWORK'])/'ah'
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SEEDS=[7,27,47]
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pct(x):return float(x.mean()*100)
class Stream:
    def __init__(self,ds,d,r):
        self.ds=ds; self.r=r
        self.b={'bank':11,'clinc':10,'few':8}[ds]
        self.k=len(d['labels']); self.t=self.k//self.b
        self.seed=2021+100*r if ds=='few' else r
        order=np.arange(self.k)
        if ds=='few':
            perm=list(order); random.Random(self.seed).shuffle(perm)
            order=np.argsort(perm)
            rng=random.Random(self.seed)
            train=np.zeros_like(d['train']);test=train.copy()
            for j in range(0,len(train),700):
                assert len(set(d['y'][j:j+700]))==1
                idx=list(range(j,j+700));rng.shuffle(idx)
                train[idx[:420]]=True;test[idx[560:]]=True
        else:
            if ds=='clinc' and r==0:
                ref=json.loads((ROOT/'clinc150_label_dict.json').read_text())
                order=np.argsort([ref[str(l)] for l in d['labels']])
            elif ds=='clinc' and r==5:pass # alphabetical, review only
            elif r:order=np.random.default_rng(r).permutation(order)
            train=d['train'];test=~train
        self.order=order
        self.y=np.argsort(order)[d['y']]
        self.train=train;self.test=test;self.val=~(train|test)
        self.i=np.flatnonzero(test);self.v=self.y[test];self.g=self.v//self.b
        self.parts=[np.flatnonzero(train&(self.y//self.b==j)) for j in range(self.t)]
        assert not (train&test).any() and len(set(np.bincount(self.v)))==1
        assert (train.sum(),test.sum())==dict(bank=(10003,3080),clinc=(15000,4500),few=(33600,11200))[ds]
        self.head=None
    def heads(self,x):
        self.head=np.empty(len(self.i),int)
        for j,p in enumerate(self.parts):
            a=Stats();a.update(x[p],self.y[p]%self.b,self.b)
            q=self.g==j
            self.head[q]=j*self.b+a.score(x[self.i[q]]).argmax(1)
        self.ok=self.head==self.v
    def meta(self):return dict(dataset=self.ds,run=self.r,order_seed=self.seed)
class Stats:
    def __init__(self):self.n=0
    def update(self,x,y,b):
        m=np.stack([x[y==k].mean(0) for k in range(b)])
        a=x-m[y];s=a.T@a
        if not self.n:self.m=m;self.S=s
        else:self.m=np.vstack([self.m,m]);self.S+=s
        self.n+=len(x)
    def cov(self):
        c=self.S/self.n;d=c.shape[0];u=c.trace()/d;a=(c*c).mean()
        den=(self.n+1)*(a-u*u/d)
        r=min(1,(a+u*u)/den) if den>0 else 1
        c*=1-r;c.flat[::d+1]+=r*u
        return c
    def score(self,q):
        w=solve(self.cov(),self.m.T,assume_a='pos',check_finite=False)
        return q@w-.5*(w.T*self.m).sum(1)
class Log:
    def __init__(self,s):
        self.s=s;self.rows=[];self.decomp=[];self.before={};self.preds={}
    def add(self,name,j,sc,seed=-1):
        s=self.s;key=f'{name}_{seed}'
        assert sc.shape==(len(s.i),(j+1)*s.b) and np.isfinite(sc).all()
        p=sc.argmax(1);route=p//s.b==s.g
        end=route&s.ok;flat=p==s.v;seen=s.g<=j;arr=s.g==j
        if not j:self.before[key]=np.zeros((3,len(p)),bool)
        if key in self.before:self.before[key][:,arr]=np.stack([route,end,flat])[:,arr]
        meta=dict(**s.meta(),method=name,seed=seed)
        row=dict(**meta,step=j+1,n=int(seen.sum()),ID=pct(route[seen]),end=pct(end[seen]),flat=pct(flat[seen]),oracle=pct(s.ok[seen]),arrival=pct(end[arr]),later_flat=pct(flat[seen&(s.g>0)]) if j else '',later_end=pct(end[seen&(s.g>0)]) if j else '')
        self.rows.append(row)
        if j!=s.t-1:return
        self.preds[key]=p.astype('int16')
        if key not in self.before:return
        old=s.g<j
        restricted=np.zeros_like(end)
        for c in range(j):
            a=s.g==c
            restricted[a]=sc[a,:(c+1)*s.b].argmax(1)//s.b==c
        restricted&=s.ok
        assert not (end&old&~restricted).any()
        r0,e0,f0=self.before[key][:,old];e=end[old];m=restricted[old]
        self.decomp.append(dict(**meta,n=int(old.sum()),at_entry=pct(e0),at_end=pct(e),drop=pct(e0)-pct(e),lost=pct(e0&~e),rescued=pct(~e0&e),rescoring=pct(e0)-pct(m),added_candidates=pct(m)-pct(e),ID_drop=pct(r0)-pct(route[old]),flat_drop=pct(f0)-pct(flat[old])))
    def write(self,prefix):
        s=self.s;k=f'{prefix}_{s.ds}{s.r}'
        save(k+'.csv',self.rows);save(k+'_drop.csv',self.decomp)
        np.savez_compressed(OUT/(k+'.npz'),idx=s.i,truth=s.v,forced=s.head,order=s.order,**self.preds)
