"""Matched comparison of source readouts, frozen source LoRA, and permuted-label LoRA. Run at repo root after extract.py."""
from pathlib import Path
import numpy as np, json,os,csv
def save(name,rows):
    with open(D/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

D=Path(__file__).resolve().parent
A=Path(os.getenv('AGWORK',str(Path.home()/'Library/Caches/sepia-ag128')))
Z=A/'transfer4'
P=Path('output/proposal_cl/transfer4/pred')
design=json.loads(Path('output/o4_direct/design.json').read_text())
tasks=['yelp','amazon','rte','cb']
kinds={'B':'base-','S':'','P':'shuffle-'}
def get(t,s,r,source='S'):
    tag=kinds[source]
    pref='related' if source=='S' else tag[:-1]
    f=np.load(Z/f'{tag}features-{t}-{s}-{r}.npz')
    g=np.load(P/f'direct-{t}-{s}-{pref}.npz')
    h=np.load(Z/f'{tag}testh-{t}-{s}.npy').astype(float)
    d=np.load(P/f'{tag}head-{t}-{r}-{s}-128.npz')
    assert (d['idx']==g['idx']).all() and (d['y']==g['y']).all()
    return dict(x=f['h'].astype(float),z=f['scores'].astype(float),y=f['y'].astype(int),id=f['idx'],xt=h,zt=g['scores'].astype(float),yt=g['y'].astype(int),it=g['idx'],fold=d['folds'])
def prepare(t,s,r):
    d={k:get(t,s,r,k) for k in kinds}
    for k in kinds:
        for fld in ['id','it','y','yt','fold']:
            assert np.array_equal(d[k][fld],d['S'][fld])
    return d
def runs():
    for s in [7,27]:
        for r in [0,1]:
            yield s,r

read=Path(os.environ.get('RQ12',str(D)))
reg=np.logspace(-4,2,13)
def ridge(X,Y):
    m=X.mean(0);n=len(X);x=X-m;scale0=np.sqrt((x**2).sum()/n)
    x=x/scale0
    lam,Q=np.linalg.eigh(x@x.T);lam=np.maximum(0,lam)
    my=Y.mean(0);z=Y-my;qz=Q.T@z
    weight=lam[None,:]/(lam[None,:]+reg[:,None])
    df=weight@(Q*Q).T+1/n
    pred=Q@(weight[:,:,None]*qz[None,:,:])
    cv=np.mean(((z[None]-pred)/(1-df)[:,:,None])**2,(1,2))
    i=cv.argmin();w=x.T@(Q@(qz/(lam+reg[i])[:,None]))
    return cv[i],lambda v: (v-m)@w/scale0+my,reg[i]
def norm(x,n):
    y=x-x[:n].mean(0)
    return y/np.sqrt((y[:n]**2).sum(1).mean())

def test(t,s,r,n):
    source={'yelp':'imdb','amazon':'yelp','rte':'mnli','cb':'mnli'}[t]
    l=prepare(t,s,r)
    with np.load(read/f'private_{t}.npz') as z:
        H=z['encoder24'].astype(float)
        assert (z['idx'][128*r:128*(r+1)]==l['B']['id']).all() and (z['idx'][256:]==l['B']['it']).all()
    E=np.vstack([H[128*r:128*r+n],H[256:]])
    q=np.vstack([l['B']['x'][:n],l['B']['xt']])
    B=np.column_stack([norm(E,n),norm(q,n)])/np.sqrt(2.)
    with np.load(D/f'private_train_{source}.npz') as a:
        lab=a['y'];X=a['h'].astype(float)
    with np.load(f'output/o4_readout/features/{source}__base.npz') as f:
        assert [v['index'] for v in design['tasks'][source]['rows'][:128]]==f['idx'][:128].tolist()
        Z0=f['h'][:128].astype(float)
    Yold=np.eye(len(np.unique(lab)))[lab]
    # Same source label budget for encoder and encoder+decoder readouts.
    Xtr=np.column_stack([norm(X,128),norm(Z0,128)])
    F1=ridge(X,Yold)[1](E)
    F2=ridge(Xtr,Yold)[1](np.column_stack([(E-X.mean(0))/np.sqrt(X.var(0).sum()),(q-Z0.mean(0))/np.sqrt(Z0.var(0).sum())]))
    ytrain=l['B']['y'][:n];yt=l['B']['yt'];Y=np.eye(len(design['tasks'][t]['labels']))[ytrain]
    v={'enc':norm(F1,n),'both':norm(F2,n)}
    for k in ['S','P']:v[k]=norm(np.vstack([l[k]['x'][:n],l[k]['xt']]),n)
    def assess(F):
        cv,f,pen=ridge(F[:n],Y);pred=f(F[n:])
        return cv,(pred.argmax(1)==yt)*100.,np.square(pred-np.eye(len(design['tasks'][t]['labels']))[yt]).sum(1)
    # Select aux blocks by train-only CV. Precompute kernels for repeated ridge fits.
    def kernel(g):
        x=g[:n];k=x@x.T;z=g[n:]@x.T;return k,z
    K={k:kernel(x) for k,x in {**v,'B':B}.items()}
    def dual(key):
        a=sum(K[k][0]*w*w for k,w in key);b=sum(K[k][1]*w*w for k,w in key)
        sc=np.trace(a)/n;a=a/sc;b=b/sc
        lam,Q=np.linalg.eigh(a);lam=np.maximum(0,lam)
        yy=Y-Y.mean(0);qz=Q.T@yy;weight=lam[None,:]/(lam[None,:]+reg[:,None])
        cv=np.mean(((yy[None]-Q@(weight[:,:,None]*qz[None,:,:]))/(1-weight@(Q*Q).T-1/n)[:,:,None])**2,(1,2))
        i=cv.argmin();pred=b@(Q@(qz/(lam+reg[i])[:,None]))+Y.mean(0)
        return cv[i],(pred.argmax(1)==yt)*100.,np.square(pred-np.eye(len(design['tasks'][t]['labels']))[yt]).sum(1)
    wt=[.5,1.,2.,4.]
    base=[ [('B',1.)] ]
    old=base+[base[0]+[(k,w)] for k in ['enc','both'] for w in wt]
    candidate={'T5':base,'label':old,'S':base+[base[0]+[('S',w)] for w in wt]}
    for m in ['S','P']:candidate['label+'+m]=old+[h+[(m,w)] for h in old for w in wt]
    assert np.allclose(assess(B)[1],dual(base[0])[1])
    rec=[];saved={}
    cache0={}
    for name,choices in candidate.items():
        for h in choices:
            if tuple(h) not in cache0:cache0[tuple(h)]=dual(h)
        pick=min(choices,key=lambda h:cache0[tuple(h)][0])
        cv,hit,sq=cache0[tuple(pick)]
        rec.append(dict(task=t,n=n,seed=s,draw=r,model=name,pick=str(pick),acc=hit.mean(),squared_error=sq.mean(),loo=cv))
        saved[name]=np.array([hit,sq])
    return rec,saved
if __name__=='__main__':
    a=[];c=[];rng=np.random.default_rng(802)
    for t in ['yelp','amazon','rte','cb']:
        for n in [32,64,128]:
            b=[]
            for s,r in runs():
                z,v=test(t,s,r,n);a.extend(z);b.append(v)
            avg={k:np.mean([j[k] for j in b],axis=0) for k in v}
            print(t,n,*[f'{k} {u[0].mean():.2f}' for k,u in avg.items()],flush=True)
            m_test=avg["T5"].shape[1]
            idx=rng.integers(0,m_test,(4000,m_test))
            for k in ['label','label+P','T5','S']:
                dif=(avg['label+S']-avg[k])*np.array([[1],[-1]])
                for i,meas in enumerate(['acc_gain','squared_error_drop']):
                    m=dif[i];lo,hi=np.quantile(m[idx].mean(1),[.025,.975])
                    c.append(dict(task=t,n=n,vs=k,outcome=meas,mean=m.mean(),lo=lo,hi=hi))
    save('fits',a);save('contrasts',c)
