from core import *
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from math import comb
def calibrate(c,h,mask,average=False):
    v=np.stack(c,2);q=np.stack(h,2)
    if average:
        # Two identical channels preserve the L2 cost of the equal-weight direction.
        v=np.repeat(v.mean(2,keepdims=True),2,axis=2)
        q=np.repeat(q.mean(2,keepdims=True),2,axis=2)
    a=v[mask].mean(0);s=v[mask].std(0)
    v=(v-a)/s;q=(q-a)/s
    n,k,d=v.shape
    Y=np.repeat(np.eye(k),46,axis=0)
    X=np.concatenate([v,np.ones((n,k,1))],2)
    def obj(beta):
        coef=beta.reshape(k,3)
        score=np.einsum('nki,ki->nk',X,coef)
        risk=-(Y*score).sum()+.5*beta@beta
        score[~mask]=-np.inf
        risk+=logsumexp(score,axis=1).sum()
        grad=np.einsum('nk,nki->ki',softmax(score,axis=1)-Y,X).ravel()+beta
        return risk,grad
    opt=minimize(obj,np.zeros(k*3),method='L-BFGS-B',jac=True,options={'maxiter':300,'ftol':1e-9})
    assert opt.success
    p=opt.x.reshape(k,3)
    return (q*p[:,:2]).sum(2)+p[:,2]
def run(b):
    f=features_v3(b);X=np.hstack([f['a'],f['b']])/np.sqrt(2)
    out=[];raw={}
    # lower rank means fewer rivals score above the true ID
    survival=np.array([comb(23-r,7)/comb(23,7) for r in range(24)])
    for sd in seeds:
        with np.load(O/f'{b}_{sd}.npz') as z:P=dict(zip(z['keys'],z['preds']))
        for alpha in [1.,.1]:
            for order in seeds:
                ids,tr,extra=layout(sd,order)
                history=np.zeros((2,len(tr),24))
                mask=np.zeros((len(tr),24),bool)
                examples=[];targets=[]
                for k,z in enumerate(zip(*[ridge_steps(f[v],tr,extra,alpha) for v in 'ac']),1):
                    t,e,_,_=map(tuple,zip(*z))
                    n=46*k
                    if k>=8:
                        rg=slice(0 if k==8 else n-46,n)
                        history[:,rg,:k]=np.stack(t)[:,rg]
                        mask[rg,:k]=True
                    if k>=2:
                        a,c=[s[-46:].argmax(1)==k-1 for s in t]
                        examples.extend(tr[n-46:n][a^c]);targets.extend(c[a^c])
                assert mask[np.arange(n),np.arange(n)//46].all()
                full=np.ones_like(mask)
                # Final scores. Test labels are used below only for evaluation.
                variants={'fixed':(e[0]+e[1])/2,'online':apply_gate((X[examples],np.array(targets,float)),X[te],e),
                     'replay':apply_gate(gate(X[tr],t),X[te],e),'class':calibrate(t,e,full),
                     'avg_class':calibrate(t,e,full,True),'stale':calibrate(history,e,mask),'masked':calibrate(t,e,mask)}
                for m,S in variants.items():
                    c=np.argsort(ids)[gold];higher=(S>S[np.arange(len(c)),c,None]).sum(1)
                    if m in ['class','online','replay','fixed']:assert np.array_equal(ids[S.argmax(1)],P[f'{alpha}_{order}_24_{m}'])
                    assert np.array_equal(higher==0,ids[S.argmax(1)]==gold)
                    raw[f'{sd}_{alpha}_{order}_{m}']=higher.astype(np.int8)
                    anchor=c<8
                    full_acc=(higher==0).mean()
                    prob=survival[higher]
                    out.append(dict(model=b,alpha=alpha,seed=sd,order=order,method=m,acc=100*full_acc,early=100*(higher[anchor]==0).mean(),late=100*(higher[~anchor]==0).mean(),
                         expected8=100*prob.mean(),expected_loss=100*(prob.mean()-full_acc),last_rival=100*(higher==1).mean()/23))
        print('ablated',b,sd,flush=True)
    write(b+'_ablation',out)
    np.savez_compressed(O/f'{b}_rank.npz',**raw)
if __name__=='__main__':
    for b in sys.argv[1:] or ['t5','mini']:run(b)
