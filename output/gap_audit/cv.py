"""Check linear scoring on the original folds and sensitivity to the fit budget."""
from design import *
from sklearn.covariance import oas
from scipy.linalg import solve
def cv():
    data={}
    for t in ORDER:
        x=train_cache(t)
        f=np.array([int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:8],'big')%3 for row in x])
        data[t]=(x.astype(float),f)
    results=[]
    for fold in range(3):
        test=np.vstack([x[f==fold] for x,f in data.values()])
        y=np.concatenate([np.full((f==fold).sum(),i) for i,(x,f) in enumerate(data.values())])
        sets=[np.random.default_rng(7+i+100*fold).permutation(x[f!=fold]) for i,(x,f) in enumerate(data.values())]
        for budget in [16,64,128,512,'all']:
            parts=[x[:budget] if budget!='all' else x for x in sets]
            mu=np.stack([x.mean(0) for x in parts])
            within=np.vstack([x-m for x,m in zip(parts,mu)])
            shrunk,coeff=oas(within,assume_centered=True)
            mats=[('L2',None),('OAS',shrunk)]
            if len(within)-len(parts)>test.shape[1]:
                mats.append(('full',within.T@within))
            for name,c in mats:
                w=mu.T if c is None else solve(c,mu.T,assume_a='pos')
                prediction=(test@w-.5*(mu*w.T).sum(1)).argmax(1)
                for i,t in enumerate(ORDER):
                    results.append(dict(fold=fold,budget=budget,metric=name,task=t,n_fit=len(parts[i]),
                                        n_test=int((y==i).sum()),errors=int(((y==i)&(prediction!=i)).sum())))
    save('cv.csv',results)
    for b in (16,64,128,512,'all'):
        for name in ['L2','full','OAS']:
            sub=[r for r in results if r['budget']==b and r['metric']==name]
            if sub:print(b,name,sum(r['errors'] for r in sub),sum(r['n_test'] for r in sub))
if __name__=='__main__':cv()
