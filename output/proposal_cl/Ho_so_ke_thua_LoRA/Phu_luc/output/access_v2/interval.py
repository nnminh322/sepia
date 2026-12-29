from results import *
from sklearn.linear_model import Ridge
def bounds(a,c,targets):
    ix=np.arange(len(a))
    A=a[ix,targets,None]-a;C=c[ix,targets,None]-c
    A[ix,targets]=1;C[ix,targets]=1
    # strict wins, represented by open intervals. Zero-measure ties excluded
    pos=(A<=0)&(C>0);neg=(A>0)&(C<=0)
    t=np.divide(A,A-C,out=np.zeros_like(A),where=pos|neg)
    lo=np.where(pos,t,0.).max(1);hi=np.where(neg,t,1.).min(1)
    ok=(lo<hi)&~((A<=0)&(C<=0)).any(1)
    mid=(lo+hi)*.5
    assert np.all(((1-mid[:,None])*a+mid[:,None]*c).argmax(1)[ok]==targets[ok])
    return lo,hi,ok
def basefit(K,alpha,yall,train,ids,inc):
    Y=np.eye(len(ids))[np.searchsorted(ids,yall[train])]
    ii=np.searchsorted(train,inc)
    fit={};test={}
    for v in 'ac':
        G,H=K[v];D=G[np.ix_(train,train)]
        A=solve(D+alpha*np.eye(len(train)),np.column_stack([Y,np.eye(len(train))[:,ii]]),assume_a='pos')
        fit[v]=Y[ii]-A[ii,:len(ids)]/A[ii,len(ids)+np.arange(len(ii)),None]
        test[v]=H[:,train]@A[:,:len(ids)]
    return bounds(fit['a'],fit['c'],Y[ii].argmax(1)),test
def run(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:normalize(z[k].astype(float)) for k in z}
    x=np.hstack([f['a'],f['b']])/np.sqrt(2)
    pred={};diagnostic=[];margins={}
    for sd in seeds:
        _,_,tr,_=sets('sgd',data,sd)
        K=parts(f,tr,te)
        for alpha in (1.,.1):
            # Collect the metrics for the final bank only once. The classifier is independent of stream order.
            score={v:scores(K,v,len(labels),alpha) for v in 'ac'}
            a,c=score['a'],score['c']
            lo,hi,ok=bounds(a,c,gold)
            margins[f'{sd}_{alpha}']=np.stack([a,c])
            for name,mask in masks.items():
                values=[ok&(lo==0)&(hi==1),ok&(lo>0)&(hi==1),ok&(lo==0)&(hi<1),ok&(lo>0)&(hi<1),~ok]
                assert (np.sum(values,0)==1).all()
                diagnostic.append(dict(model=b,seed=sd,alpha=alpha,subset=name,**{k:v[mask].mean()*100 for k,v in zip(['any','need_more','need_less','interior','impossible'],values)}))
            for order in seeds:
                perm=np.random.default_rng(order).permutation(len(labels))
                archive=[]
                for step in [8,16,24]:
                    ids=np.sort(perm[:step]);arr=perm[step-8:step]
                    train=np.flatnonzero(np.isin(y[tr],ids));inc=np.flatnonzero(np.isin(y[tr],arr))
                    (l,h,valid),test=basefit(K,alpha,y[tr],train,ids,inc)
                    archive.append((tr[inc[valid]],.5*(l+h)[valid]))
                    if step==16:continue
                    ix=np.concatenate([r for r,t in archive]);target=np.concatenate([t for r,t in archive])
                    assert not set(ix)&set(te)
                    w=Ridge(alpha=1.).fit(x[ix],target).predict(x[te]).clip(0,1)
                    if step==24:np.testing.assert_allclose(test['a'],a,atol=1e-8)
                    for name,u in [('interval',w),('constant',np.full(len(w),target.mean())),('avg',np.full(len(w),.5))]:
                        s=test['a']*(1-u[:,None])+test['c']*u[:,None]
                        pred[f'{sd}_{order}_{alpha}_{step}_{name}']=ids[s.argmax(1)].astype(np.int8)
                    pred[f'{sd}_{order}_{alpha}_{step}_weight']=w.astype(np.float32)
        print(b,sd,flush=True)
    np.savez_compressed(outdir/f'{b}_interval.npz',**pred)
    np.savez_compressed(outdir/f'{b}_scores.npz',**margins)
    save(str(outdir/f'{b}_bounds'),diagnostic)
if __name__=='__main__':
    for b in ['mini','t5']:run(b)
