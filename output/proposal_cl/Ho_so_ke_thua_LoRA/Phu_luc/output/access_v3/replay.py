from core import *
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
def calibrated(t,ev):
    v=np.stack(t,2)
    h=np.stack(ev,2)
    avg=v.mean((0,1));scale=v.std((0,1))
    v=(v-avg)/scale;h=(h-avg)/scale
    n,k,_=v.shape
    Y=np.repeat(np.eye(k),46,axis=0)
    X=np.concatenate([v,np.ones((n,k,1))],2)
    out={}
    for name,d in [('shared',1),('class',k)]:
        def obj(beta):
            b=beta.reshape(d,3)
            logits=np.einsum('nki,ki->nk',X,b)
            loss=logsumexp(logits,axis=1).sum()-(Y*logits).sum()+.5*beta@beta
            grad=np.einsum('nk,nki->ki',softmax(logits,axis=1)-Y,X)
            if d==1:grad=grad.sum(0)
            return loss,grad.ravel()+beta
        opt=minimize(obj,np.zeros(d*3),method='L-BFGS-B',jac=True,options={'maxiter':300,'ftol':1e-9})
        assert opt.success,opt.message
        p=opt.x.reshape(d,3)
        out[name]=(h*p[:,:2]).sum(2)+p[:,2]
    # More flexible classifier, choices can depend on other candidates' scores.
    clf=LogisticRegression(C=1.,max_iter=500,tol=1e-5,solver='lbfgs')
    clf.fit(v.reshape(n,-1),Y.argmax(1))
    out['stack']=clf.decision_function(h.reshape(len(h),-1))
    return out
def run(b):
    f=features_v3(b)
    X=np.hstack([f['a'],f['b']])/np.sqrt(2)
    with np.load(outdir/f'{b}_sequence.npz') as z:ref=dict(z)
    with np.load(outdir/f'{b}_held.npz') as z:held=dict(z)
    history=[];start=time.time()
    for sd in seeds:
        raw={}
        for alpha in (1.,.1):
            for order in seeds:
                ids,tr,extra=layout(sd,order)
                archive=[];seen=[]
                states={name:(np.full(24,.5),np.zeros(24)) for name in ('bias','admit')}
                for k,pack in enumerate(zip(*[ridge_steps(f[v],tr,extra,alpha) for v in 'ac']),1):
                    if k==1:continue
                    t,ev,e,grp=map(tuple,zip(*pack))
                    n=46*k
                    xd=X[tr[:n]]
                    truth=np.arange(n)//46
                    right=[s.argmax(1)==truth for s in t]
                    conflict=right[0]^right[1]
                    archive.extend(tr[:n][-46:][conflict[-46:]])
                    seen.extend(right[1][-46:][conflict[-46:]])
                    fixed_t=(t[0]+t[1])/2
                    old=fixed_t[:,:-1]
                    coefs={}
                    for name,(w,bias) in states.items():
                        prev=mix([u[:,:-1] for u in t],w[:k-1],bias[:k-1])
                        w[k-1],bias[k-1]=entrant(t,prev,name=='bias')
                        coefs[name]=(w[k-1],bias[k-1])
                    if k<8:continue
                    prefix=f'{alpha}_{order}_{k}_'
                    fits={'online':(X[archive],np.array(seen,float)),'replay':gate(xd,t),'group':gate(xd,grp),'extra':gate(X[extra[:n]],e)}
                    scores={'fixed':(ev[0]+ev[1])/2,'local':ev[0],'window':ev[1]}
                    for name,fit in fits.items():scores[name]=apply_gate(fit,X[te],ev)
                    scores.update(calibrated(t,ev))
                    for name,(w,bias) in states.items():scores[name]=mix(ev,w[:k],bias[:k])
                    for m in ('single','singlebias'):
                        w,bias=entrant(t,old,m=='singlebias')
                        coefs[m]=(w,bias)
                        s=scores['fixed'].copy()
                        s[:,-1]=ev[0][:,-1]*(1-w)+ev[1][:,-1]*w+bias
                        scores[m]=s
                    meta=dict(seed=sd,alpha=alpha,order=order,step=k,arrival=ids[k-1],online=len(archive),replay=conflict.sum(),group=len(fits['group'][1]),extra=len(fits['extra'][1]),old_new_labels=sum(conflict[:-46]))
                    for name,(w,bias) in coefs.items():meta[name+'_w']=w;meta[name+'_bias']=bias
                    history.append(meta)
                    for m,s in scores.items():
                        assert np.isfinite(s).all()
                        p=predict(s,ids)
                        raw[prefix+m]=p
                        raw[prefix+m+'_minus']=predict(s[:,:-1],ids)
                        if k==24:raw[prefix+m+'_8']=predict(s[:,:8],ids)
                        if m in ('fixed','local','window','online') and k in [8,16,24]:
                            key=f'{sd}_{order}_{alpha}_{k}_{m}'
                            assert np.array_equal(ref[key],p),key
                            if k==24:assert np.array_equal(held[key],ids[s[:,:8].argmax(1)])
                print(b,sd,alpha,order,'seconds',round(time.time()-start,1),flush=True)
        keys=list(raw)
        np.savez_compressed(O/f'{b}_{sd}.npz',keys=keys,preds=np.stack([raw[key] for key in keys]))
        write(f'{b}_history',history)
if __name__=='__main__':
    for b in sys.argv[1:] or ['t5','mini']:run(b)
