"""A-D,H, entity baseline, offline logistic reference and frozen-score diagnostics."""
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import oas
def subspace(x,y,q,b,rank=8):
    # Class affine PCA, smallest squared orthogonal residual (drop common ||q||^2).
    m=np.stack([x[y==k].mean(0) for k in range(b)])
    axes=[]
    for k in range(b):
        h=x[y==k]-m[k]
        w,u=eigh(h@h.T,subset_by_index=(len(h)-rank,len(h)-1))
        axes.append((u.T@h)/np.sqrt(w[:,None]))
    p=np.stack(axes);z=(q@p.reshape(-1,x.shape[1]).T).reshape(len(q),b,rank)
    z-=np.einsum('ijk,ik->ij',p,m)
    return 2*q@m.T-(m*m).sum(1)+(z*z).sum(2)
def joint(x,y,q,cov):
    L=cholesky(cov,lower=True)
    mu=x.mean(0)
    def white(x):return solve_triangular(L,(x-mu).T,lower=True).T/32
    model=LogisticRegression(C=10,max_iter=300).fit(white(x),y)
    assert max(model.n_iter_)<300
    return model.decision_function(white(q))
def run(ds,runs=None):
    start=time.time()
    data=dict(np.load(Z/f'{ds}.npz'));z=data.pop('z').astype(float)
    cache={}
    for r in (runs if runs is not None else range(6 if ds=='clinc' else 5)):
        s=Stream(ds,data,r);s.heads(z[0]);log=Log(s)
        stats=[Stats() for _ in z];sub=[];fin={}
        for j,p in enumerate(s.parts):
            y=s.y[p]%s.b
            sub.append(subspace(z[0,p],y,z[0,s.i],s.b))
            log.add('C',j,np.hstack(sub))
            for l,(a,x) in enumerate(zip(stats,z)):
                a.update(x[p],y,s.b)
                sc=a.score(x[s.i]);name=['B','D','Ent'][l]
                log.add(name,j,sc)
                if not l:
                    log.add('A',j,x[s.i]@(a.m/np.linalg.norm(a.m,axis=1,keepdims=True)).T)
                    log.add('H',j,np.eye((j+1)*s.b)[s.head.clip(max=(j+1)*s.b-1)])
                if j!=s.t-1:continue
                fin[name]=sc
                if l==1:continue
                u=s.y[s.train];t=x[s.train]
                # Independent batch check for the final streaming decisions.
                cov=oas(t-a.m[u],assume_centered=True)[0]
                np.testing.assert_allclose(a.cov(),cov,rtol=1e-7,atol=1e-10)
                w=solve(cov,a.m.T,assume_a='pos')
                ref=x[s.i]@w-.5*(w.T*a.m).sum(1)
                assert np.array_equal(ref.argmax(1),sc.argmax(1))
                # Sharing an order-invariant final fit across permutations of identical train/test.
                key=(l,r if ds=='few' else 0)
                if key not in cache:
                    cache[key]=joint(t,data['y'][s.train],x[s.i],cov)
                log.add('J' if not l else 'JEnt',j,cache[key][:,s.order])
        log.write('fixed')
        np.savez(Z/f'{ds}{r}_scores.npz',**fin,train_means=stats[0].m,cov=stats[0].cov())
        print(ds,r,round(time.time()-start,1),[(row['method'],round(row['end'],2)) for row in log.rows if row['step']==s.t])
if __name__=='__main__':
    for ds in sys.argv[1:]:run(ds)
