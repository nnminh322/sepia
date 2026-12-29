from results import *
from sklearn.linear_model import Ridge

def derive(scores,target):
    z=scores[np.arange(len(scores)),target,None]
    assert ((scores==z).sum(1)==1).all()
    return 1+(scores>z).sum(1)
def run(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:normalize(z[k].astype(float)) for k in z}
    x=np.hstack([f['a'],f['b']])/np.sqrt(2)
    predictions={};lab=[]
    for sd in seeds:
        _,_,tr,tt=sets('sgd',data,sd);assert np.array_equal(tt,te)
        kern=parts(f,tr,te)
        for alpha in (1.,.1):
            fixed={v:scores(kern,v,len(labels),alpha) for v in ('a','c','ab')}
            for order in seeds:
                perm=np.random.default_rng(order).permutation(len(labels));archive=[]
                for step in (8,16,24):
                    # Out-of-fold labels for incoming examples with all earlier supports in the fit.
                    ids=np.sort(perm[:step]);arr=perm[step-8:step]
                    use=np.flatnonzero(np.isin(y[tr],ids))
                    inc=np.flatnonzero(np.isin(y[tr],arr))
                    old=np.setdiff1d(use,inc)
                    # Exact ridge LOO prediction via diagonal hat matrix. Only aggregate
                    # X'X, X'Y and the incoming example are needed by a primal implementation.
                    Y=np.eye(len(ids))[np.searchsorted(ids,y[tr[use]])]
                    rank=[];test={}
                    ii=np.searchsorted(use,inc)
                    for v in ['a','c']:
                        G,H=kern[v];M=G[np.ix_(use,use)]
                        A=solve(M+alpha*np.eye(len(use)),np.column_stack([Y,np.eye(len(use))[:,ii]]),assume_a='pos')
                        S=Y[ii]-A[ii,:step]/A[ii,step+np.arange(len(ii)),None]
                        rank.append(derive(S,Y[ii].argmax(1)))
                        if step==8 or step==24:
                            test[v]=H[:,use]@A[:,:step] if step==8 else fixed[v]
                        if sd==order==7:
                            keep=use[use!=inc[0]]
                            check=G[inc[0],keep]@solve(G[np.ix_(keep,keep)]+alpha*np.eye(len(keep)),np.delete(Y,ii[0],axis=0),assume_a='pos')
                            np.testing.assert_allclose(check,S[0],atol=1e-8)
                    ra,rc=rank
                    D=np.column_stack([1/rc-1/ra,(rc==1)*1.-(ra==1),seen[tr[inc]]*2.-1])
                    archive.append((tr[inc],D))
                    if step==16:continue
                    train=np.concatenate([a for a,d in archive]);target=np.vstack([d for a,d in archive])
                    assert not set(te)&set(train) and np.array_equal(sorted(train),sorted(tr[use]))
                    w=Ridge(alpha=1.).fit(x[train],target).predict(x[te])
                    a,c=test['a'],test['c']
                    p={'local':a.argmax(1),'window':c.argmax(1),'avg':(a+c).argmax(1),
                       'concat':(scores(parts(f,tr[use],te), 'ab',step,alpha) if step==8 else fixed['ab']).argmax(1)}
                    for j,name in enumerate(('rank','binary','frames')):
                        p[name]=np.where(w[:,j]>0,p['window'],p['local'])
                    for name,values in p.items():predictions[f'{sd}_{order}_{alpha}_{step}_{name}']=ids[values].astype(np.int8)
        print(b,sd,flush=True)
    np.savez_compressed(outdir/f'{b}_survival.npz',**predictions)
if __name__=='__main__':
    for b in ['mini','t5']:run(b)
