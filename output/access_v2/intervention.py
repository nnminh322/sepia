"""Exploratory competitor-dependent supervision. Independent offline reconstruction per stream."""
from results import *
from sklearn.linear_model import Ridge
def describe(views,mat,fix=None):
    logits=[u@w for u,w in zip(views,mat)]
    if fix is not None:logits=[s-h[:,None]*err for s,(h,err,d) in zip(logits,fix)]
    a,c=[s.argmax(1) for s in logits]
    ids=np.arange(len(a))
    F=[]
    for j,(u,w) in enumerate(zip(views,mat)):
        r=w[:,a].T-w[:,c].T
        if fix is not None:
            h,err,d=fix[j]
            r-=d*(err[ids,a]-err[ids,c])[:,None]
        F.append((1-2*j)*r*u)
        np.testing.assert_allclose(F[-1].sum(1),(1-2*j)*(logits[j][ids,a]-logits[j][ids,c]),atol=1e-8)
    margin=np.c_[F[0].sum(1),F[1].sum(1)]
    return logits,np.hstack(F),margin
def fit_gate(x,t,q):
    # Average train row norm set to one. Same unit penalty as online.py.
    if len(t)==0:return np.full((len(q),1),.5)
    scale=np.maximum(np.sqrt((x*x).sum(1).mean()),1e-9)
    return Ridge(alpha=1.).fit(x/scale,t).predict(q/scale).clip(0,1)[:,None]
def run(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:normalize(z[k].astype(float)) for k in z}
    actual={};sizes=[]
    for seed in seeds:
        _,_,tr,_=sets('sgd',data,seed)
        views=[f['a'],f['c']]
        for alpha in [1.,.1]:
            for order in seeds:
                ids=np.random.default_rng(order).permutation(24)
                xs=[];ms=[];ys=[];strict=[]
                for step in range(2,25):
                    current=tr[y[tr]==ids[step-1]]
                    use=tr[np.isin(y[tr],ids[:step])]
                    Y=np.eye(step)[np.argsort(ids)[y[use]]]
                    k=np.flatnonzero(y[use]==ids[step-1]);assert np.array_equal(use[k],current)
                    coef=[];fix=[]
                    for v in views:
                        u=v[use];G=u@u.T
                        A=solve(G+alpha*np.eye(len(u)),np.column_stack([Y,np.eye(len(u))[:,k]]),assume_a='pos')
                        w=u.T@A[:,:step];coef.append(w)
                        d=A[k,step+np.arange(len(k))]
                        fix.append((1-alpha*d,A[k,:step]/d[:,None],A[:,step:].T@u))
                    logits,X,M=describe([v[current] for v in views],coef,fix)
                    r1,r2=[(s>s[:,[-1]]).sum(1) for s in logits]
                    usecase=(r1==0)^(r2==0)
                    strict.extend((r1+r2==1)[usecase])
                    xs.append(X[usecase]);ms.append(M[usecase]);ys.extend((r2==0)[usecase])
                    if step not in (8,24):continue
                    sizes.append(dict(model=b,alpha=alpha,seed=seed,order=order,step=step,conflict=len(ys),pivotal=sum(strict)))
                    for n in ([8] if step==8 else [8,24]):
                        (s,t),x,m=describe([v[te] for v in views],[w[:,:n] for w in coef])
                        for rule,mask in [('all',np.ones(len(ys),bool)),('pivot',np.array(strict,bool))]:
                            for mode,feat,test in [('dims',xs,x),('margins',ms,m)]:
                                gate=fit_gate(np.vstack(feat)[mask],np.array(ys,float)[mask],test)
                                pred=ids[((1-gate)*s+gate*t).argmax(1)]
                                actual[f'{seed}_{order}_{alpha}_{step}_{n}_{rule}_{mode}']=pred.astype(np.int8)
        print(b,seed,flush=True)
    save(str(outdir/f'{b}_sizes'),sizes)
    np.savez_compressed(outdir/f'{b}_pivot.npz',**actual)
if __name__=='__main__':
    for b in ('mini','t5'):run(b)
