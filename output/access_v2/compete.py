from pilot import *
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression

def contest(a,b,gold,kind):
    r=np.arange(len(a));i=a.argmax(1);j=b.argmax(1)
    if kind=='pair':
        u=a[r,gold,None]-a;v=b[r,gold,None]-b
        flip=u*v<0
        l,c=np.where(flip)
        return np.c_[abs(u[l,c]),abs(v[l,c])],(v[l,c]>0),1./flip.sum(1)[l]
    x=np.c_[a[r,i]-a[r,j],b[r,j]-b[r,i]]
    if kind=='predict':return i,j,x
    ok=(i!=j)&((i==gold)|(j==gold))
    return x[ok],j[ok]==gold[ok],np.ones(sum(ok))
def gate(a,b,gold,kind):
    x,target,weights=contest(a,b,gold,kind)
    if len(np.unique(target))<2:return lambda q:np.ones(len(q),bool)
    scale=x.std(0).clip(min=1e-8)
    fit=LogisticRegression().fit(x/scale,target,sample_weight=weights)
    return lambda q:fit.predict(q/scale)
def cv(f,train,y):
    cats,g=np.unique(y[train],return_inverse=True)
    oof={v:np.zeros((len(train),len(cats))) for v in ['q','qp','qsu']}
    for fit,val in GroupKFold(n_splits=5).split(train,groups=[data[i]['group'] for i in train]):
        K=parts(f,train[fit],train[val])
        for v in oof:
            a,b=[sum(p)/len(v) for p in zip(*[K[c] for c in v])]
            oof[v][val]=b@solve(a+np.eye(len(a)),np.eye(len(cats))[g[fit]],assume_a='pos')
    return oof,g
def run(b,j):
    f=features(b,j)
    with np.load(W/f'sgd_{b}_short.npz') as cache:
        f.update({k:normalize(cache[k].astype(float)) for k in cache})
    keep={};controls={}
    for sd in seeds:
        labels,y,tr,te=sets('sgd',data,sd);k=len(labels)
        K=parts(f,tr,te)
        final={v:scores(K,v,k) for v in ['q','qp','qsu','a','ab','c']}
        for v,s in final.items():controls[f'{sd}_{v}']=s.argmax(1)
        for v in ['q','qp','qsu','ab']:
            for t in [.1,10.]:
                controls[f'{sd}_{v}{t}']=scores(K,v,k,t).argmax(1)
            z=np.hstack([f[h] for h in v])/np.sqrt(len(v))
            controls[f'{sd}_{v}_intercept']=RidgeClassifier(alpha=1).fit(z[tr],y[tr]).predict(z[te])
        for order in seeds:
            ids=np.random.default_rng(order).permutation(k)
            base=np.sort(ids[:8]);train=tr[np.isin(y[tr],base)]
            oof,g=cv({c:f[c] for c in 'qsup'},train,y)
            K0=parts({c:f[c] for c in 'qsup'},train,te)
            early={v:scores(K0,v,8) for v in oof}
            for v in ['qp','qsu']:
                policies={a:gate(oof['q'],oof[v],g,a) for a in ['stack','pair']}
                for step,bank,m in [(8,base,early),(24,np.arange(k),final)]:
                    i,h,X=contest(m['q'],m[v],None,'predict')
                    preds={'local':i,'joint':h,'avg':(m['q']+m[v]).argmax(1),'oracle':np.where(bank[i]==y[te],i,h)}
                    preds.update({a:np.where(policy(X),h,i) for a,policy in policies.items()})
                    for name,p in preds.items():
                        keep[f'{sd}_{order}_{v}_{step}_{name}']=bank[p]
        print(b,sd,flush=True)
    for key,values in [('stream',keep),('control',controls)]:
        np.savez_compressed(outdir/f'{b}_{key}.npz',**{k:v.astype(np.int8) for k,v in values.items()})
if __name__=='__main__':
    for b,j in [('mini',6),('t5',24)]:run(b,j)
