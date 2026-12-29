from common import *
from scipy.linalg import solve,svd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.covariance import oas
from sklearn.linear_model import RidgeClassifier
import time

def data(n):
    raw=(W/f'{n}.json').read_bytes()
    with np.load(W/f'{n}.npz') as a:
        assert a['tag']==sha(raw+(H/'encode.py').read_bytes())
        return json.loads(raw),{k:a[k].astype(float) for k in a if k!='tag'}
def indices(rows,fit='native'):
    labels=sorted(set(r['task'] for r in rows))
    y=np.array([labels.index(r['task']) for r in rows])
    tr=np.array([i for i,r in enumerate(rows) if r['split']=='train' and r['view']==fit])
    te=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
    return labels,y,tr,te
def group(x,y):return [x[y==j] for j in np.unique(y)]
def maha(train,q):
    mean=np.stack([a.mean(0) for a in train])
    residual=np.concatenate([a-m for a,m in zip(train,mean)])
    if np.max(np.abs(residual))<1.e-10:
        # Each class has one unique feature: common isotropic zero-noise limit.
        print('Zero within-class variance -> nearest Euclidean mean',flush=True)
        return q@mean.T-.5*np.square(mean).sum(1)
    cov,sh=oas(residual,assume_centered=True)
    w=solve(cov,mean.T,assume_a='pos')
    return q@w-0.5*(mean*w.T).sum(1)
def cosine(train,q):
    mean=np.stack([a.mean(0) for a in train])
    return normalize(q)@normalize(mean).T
def sub(train,q):
    values=[]
    for a in train:
        m=a.mean(0)
        _,sig,vt=svd(a-m,full_matrices=False,check_finite=False)
        b=vt[:min(8,int((sig>1e-10).sum()))]
        d=q-m
        values.append(np.square(d@b.T).sum(1)-np.square(d).sum(1))
    return np.stack(values,1)
def scores(rows,x,labels,y,tr,te):
    def tf(field):
        v=TfidfVectorizer(ngram_range=(1,2))
        a=v.fit_transform([rows[i][field] for i in tr]);q=v.transform([rows[i][field] for i in te])
        means=normalize(np.vstack([np.asarray(a[y[tr]==j].mean(0)) for j in range(len(labels))]))
        return q@means.T
    yield 'text','tfidf',tf('text')
    if 'query' in rows[0]:yield 'instruction','tfidf',tf('query')
    for k,a in x.items():
        parts=group(a[tr],y[tr]);q=a[te]
        yield k,'maha',maha(parts,q)
        if k in ('all24','head24'):
            yield k,'cosine',cosine(parts,q)
            yield k,'sub8',sub(parts,q)
            m=RidgeClassifier(alpha=1,class_weight='balanced').fit(normalize(a[tr]),y[tr])
            yield k,'ridge',m.decision_function(normalize(q))
def pack(n,rows,labels,y,tr,te,fit,it):
    outputs=[];per=[];pred={}
    view=np.array([rows[i]['view'] for i in te])
    for k,method,s in it:
        assert s.shape==(len(te),len(labels)) and np.isfinite(s).all()
        p=s.argmax(1)
        pred[k+'_'+method]=p
        for v in sorted(set(view)):
            ix=view==v
            correct=p[ix]==y[te[ix]]
            cm=np.bincount(y[te[ix]],minlength=len(labels))
            counts=np.bincount(y[te[ix]][correct],minlength=len(labels))
            assert min(cm)>0
            d=dict(dataset=n,fit=fit,view=v,feature=k,rule=method)
            for l,j in enumerate(labels):
                per.append(dict(**d,label=j,n=cm[l],correct=counts[l],acc=100*counts[l]/cm[l]))
            if n in ('mams','wnut'):
                subset=[rows[i] for i in te[ix]]
                assert all(a['idx']==b['idx'] and a['task']==b['other'] and a['gold']!=b['gold'] for a,b in zip(subset[::2],subset[1::2]))
                rival=np.array([labels.index(r['other']) for r in subset])
                both=100*np.mean(correct[::2]&correct[1::2])
                wrong=100*np.mean(p[ix]==rival)
                delta=s[ix][np.arange(ix.sum()),y[te[ix]]]-s[ix][np.arange(ix.sum()),rival]
                forced=100*np.mean((delta>0)+.5*(delta==0))
            else:both=wrong=forced=''
            outputs.append(dict(**d,n=ix.sum(),correct=sum(correct),accuracy=100*correct.mean(),macro=100*np.mean(counts/cm),
                              pair_both=both,wrong_other=wrong,two_way=forced))
    predictions=[dict(dataset=n,fit=fit,row=i,view=rows[i]['view'],idx=rows[i]['idx'],gold=rows[i]['task'],
         **{m:labels[p[j]] for m,p in pred.items()}) for j,i in enumerate(te)]
    return outputs,per,predictions
def run(n):
    rows,x=data(n)
    start=time.time()
    result=[];per=[];pred=[]
    for fit in (['native','body'] if n=='super' else ['seen','train_single'] if n in ('mams','wnut') else ['native']):
        labels,y,tr,te=indices(rows,fit)
        r,d,p=pack(n,rows,labels,y,tr,te,fit,scores(rows,x,labels,y,tr,te))
        result+=r;per+=d;pred+=p
    print(n,round(time.time()-start,2),flush=True)
    for key,vals in [('results',result),('labels',per),('pred',pred)]:save(n+'_'+key,vals)
if __name__=='__main__':
    for n in sys.argv[1:] or ['bank','clinc','super','mams','wnut']:run(n)
