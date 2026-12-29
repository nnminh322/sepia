from base import *
import time
from scipy.linalg import solve,svd
from sklearn.covariance import oas
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
def load_features(d,b):
    path=W/f'{d}_{b}.npz'
    with np.load(path) as f:
        raw=(W/(d+'_rows.json')).read_bytes()
        assert f['tag']==digest(raw+(H/'features.py').read_bytes()+(H.parent/'id_ext/encode.py').read_bytes()+(H.parent/'ag128/t5mlx.py').read_bytes())
        return {k:f[k].astype(float) for k in f if k!='tag'}
def summary(a):
    m=a.mean(1)
    return m,(a-m[:,None,:]).reshape(-1,a.shape[2])
def maha(means,resid,q,dual=False):
    if not dual:
        cov,_=oas(resid,assume_centered=True)
        w=solve(cov,means.T,assume_a='pos',check_finite=False)
    else:
        n,p=resid.shape
        G=resid@resid.T
        avg=G.trace()/(n*p);a=np.sum(G*G)/(n*p)**2
        den=(n+1)*(a-avg*avg/p)
        rho=min((a+avg*avg)/den,1.) if den>0 else 1.
        lam=rho*avg;f=(1-rho)/n
        C=f*G;C.flat[::n+1]+=lam
        w=(means.T-f*resid.T@solve(C,resid@means.T,assume_a='pos',check_finite=False))/lam
    return q@w-.5*(means*w.T).sum(1)
def classic(x,tr,te,y,k,extra):
    a=x[tr].reshape(k,-1,x.shape[1]);q=x[te];m,r=summary(a)
    out={'maha':maha(m,r,q)}
    if extra:
        out['cos']=normalize(q)@normalize(m).T
        out['ridge']=RidgeClassifier(alpha=1).fit(normalize(x[tr]),y[tr]).decision_function(normalize(q))
        s=[]
        for u,v in zip(a,m):
            _,sig,b=svd(u-v,full_matrices=False,check_finite=False)
            basis=b[:min(8,int((sig>1e-9).sum()),max(1,len(u)//2))]
            s.append(np.square((q-v)@basis.T).sum(1)-np.square(q-v).sum(1))
        out['sub']=np.stack(s,1)
    return out
def tfidf(texts,tr,te,k):
    v=TfidfVectorizer(ngram_range=(1,2))
    f=v.fit_transform([texts[i] for i in tr])
    means=np.stack([np.asarray(f[ix].mean(0)).ravel() for ix in np.split(np.arange(len(tr)),k)])
    return v.transform([texts[i] for i in te])@normalize(means).T
def predict(d,b):
    rows=load(d)
    feat=load_features(d,b)
    last='24' if b=='t5' else '6'
    out=[];scores=[];support=[];pack={}
    for seed in seeds:
        labels,y,tr,te=sets(d,rows,seed);k=len(labels)
        assert np.array_equal(y[tr],np.repeat(np.arange(k),len(tr)//k))
        actual=y[te];pred={}
        for i in tr:support.append(dict(seed=seed,row=i))
        if b=='t5':
            for v in (['full','query'] if rows[0]['c'] else ['full']):
                pred['tfidf_'+v]=tfidf([r['q']+(' '+r['c'] if v=='full' else '') for r in rows],tr,te,k)
        for name,x in feat.items():
            for method,s in classic(x,tr,te,y,k,name in ('full'+last,'query'+last,'only'+last)).items():
                pred[method+'_'+name]=s
        for method,s in pred.items():
            assert s.shape==(len(te),k) and np.isfinite(s).all()
            scores.append(dict(dataset=d,encoder=b,seed=seed,method=method,n=len(te),correct=sum(s.argmax(1)==actual),acc=100*np.mean(s.argmax(1)==actual)))
            if method.startswith('maha_') and method.endswith(last):pack[f'{seed}_{method}']=s
        ranks={m:s.argmax(1) for m,s in pred.items()}
        for j,i in enumerate(te):
            out.append(dict(seed=seed,row=i,gold=actual[j],**{m:v[j] for m,v in ranks.items()}))
    save(f'{d}_{b}_pred',out);save(f'{d}_{b}_scores',scores);save(d+'_support',support)
    np.savez(W/f'{d}_{b}_logits.npz',**pack)
if __name__=='__main__':
    for d in sys.argv[2:] or datasets:
        b=sys.argv[1]
        while not (W/f'{d}_{b}.npz').exists():time.sleep(3)
        t=time.time();predict(d,b);print(d,b,round(time.time()-t,1),flush=True)
