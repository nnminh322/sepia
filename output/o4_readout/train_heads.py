"""Fit small multinomial heads with a frozen score offset. No held-out input is used in model selection."""
from shared import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
import time
VARIANTS=('residual','scores','linear')
def features(a,variant):
    z=np.asarray(a['z'],np.float64)
    x=np.asarray(a['h'],np.float64) if variant!='scores' else z
    offset=z if variant!='linear' else np.zeros_like(z)
    return x,offset

def nll(z,y):
    return logsumexp(z,axis=1)-z[np.arange(len(y)),y]

def project(x):
    # Isometric reduction to the training span when the feature width exceeds n.
    center=x.mean(axis=0)
    x=x-center
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    if scale<1e-12:scale=1.
    x=x/scale
    basis=None
    if x.shape[1]>len(x):
        basis=np.linalg.qr(x.T,mode='reduced')[0]
        x=x@basis
    return np.column_stack([x,np.ones(len(x))]),(center,scale,basis)

def solve(data,transform,offset,y,penalty):
    n,p=data.shape
    k=offset.shape[1]
    def objective(w):
        z=data@w.reshape(p,k)+offset
        z-=z.max(axis=1,keepdims=True)
        a=np.exp(z)
        den=a.sum(axis=1,keepdims=True)
        pr=a/den
        loss=np.mean(np.log(den[:,0])-z[np.arange(n),y])+penalty*(w@w)/2
        pr[np.arange(n),y]-=1.
        grad=(data.T@pr).ravel()/n+penalty*w
        return loss,grad
    init=np.zeros(p*k)
    res=minimize(objective,init,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=2500,ftol=1e-13,gtol=1e-8,maxcor=20,maxls=40))
    err=float(np.max(abs(res.jac)))
    assert np.isfinite(res.fun) and err<2e-6,(res.message,err,penalty)
    center,scale,basis=transform
    mat=res.x.reshape(p,k)
    w=mat[:-1]
    if basis is not None:w=basis@w
    w=w/scale
    b=mat[-1]-center@w
    return np.vstack([w,b]),err

def logits(x,offset,w):
    return offset+x@w[:-1]+w[-1]

def train(x,offset,y,splits,grid):
    assert len(x)==len(y)==len(offset)==128 and offset.shape[1]==len(set(y))
    cv=np.empty((len(grid),128),dtype=float)
    cv[0]=nll(offset,y)
    maxerr=0.
    for fold in range(3):
        tr=splits!=fold
        data,trans=project(x[tr])
        for j,penalty in enumerate(grid[1:],1):
            w,err=solve(data,trans,offset[tr],y[tr],penalty)
            maxerr=max(maxerr,err)
            cv[j,~tr]=nll(logits(x[~tr],offset[~tr],w),y[~tr])
    assert np.isfinite(cv).all()
    means=cv.mean(axis=1)
    choice=int(np.argmin(means))
    if choice:
        data,trans=project(x)
        w,err=solve(data,trans,offset,y,grid[choice])
        maxerr=max(maxerr,err)
        assert np.allclose(data[:,-1],1)
    else:w=np.zeros((x.shape[1]+1,offset.shape[1]))
    return w,means,choice,maxerr

def folds_for(y,seed):
    ix=np.full(len(y),-1,dtype=int)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
    for j,(tr,valid) in enumerate(cv.split(np.zeros(len(y)),y)):
        assert len(set(y[tr]))==len(set(y[valid]))==len(set(y))
        ix[valid]=j
    assert np.all(ix>=0)
    return ix

def fit_group(t,src,d,tag):
    f=keypath(t,src)
    out=OUT/'heads'/f.name
    if out.exists():
        with np.load(out) as old:assert old['design'].item()==tag and old['input_hash'].item()==digest(f)
        return
    start=time.monotonic()
    labels=order_labels(t)
    y=np.array([labels.index(r['gold']) for r in v.D['tasks'][t]['rows'][:128]])
    splits=np.stack([folds_for(y,s) for s in d['seeds']])
    result=dict(folds=splits,design=tag,input_hash=digest(f),seeds=d['seeds'],labels=np.array(labels))
    with np.load(f) as a:
        assert a['design'].item()==tag and list(a['labels'])==labels
        for name in VARIANTS:
            x,o=features(a,name)
            fits=[train(x[:128],o[:128],y,fold,d['grid']) for fold in splits]
            for stat,values in zip(('weights','cv','choice','error'),zip(*fits)):
                result[name+'_'+stat]=np.stack(values)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**result)
    tmp.replace(out)
    print(t,src,'fits',len(splits)*len(VARIANTS),'time',round(time.monotonic()-start,2),flush=True)

def main():
    d=load(OUT/'design.json')
    assert d['protocol']==digest(OUT/'protocol.md') and d['folds']==3
    tag=digest(OUT/'design.json')
    for t in v.ORDER:
        for src in dict.fromkeys(views(d,t).values()):
            f=keypath(t,src)
            if '--follow' in sys.argv:
                deadline=time.monotonic()+1200
                while not f.exists():
                    if time.monotonic()>deadline:raise TimeoutError(str(f))
                    time.sleep(2)
            fit_group(t,src,d,tag)
    print('HEADS COMPLETE',flush=True)
if __name__=='__main__':main()
