from data import *
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn import functional as F

def main():
    torch.set_num_threads(4)
    orig=list(csv.DictReader((H/'stress_queries.csv').open()))
    extra=list(csv.DictReader((H/'coverage_queries.csv').open()))
    tag=np.load(D/'cover_tag.npz')
    assert digest(H/'coverage_queries.csv')==tag['tag'] and digest(H/'coverage.py')==tag['source']
    s=np.load(D/'stress.npz')
    assert digest(H/'stress_queries.csv')==s['tag']
    h=np.load(D/'tokens.npy',mmap_mode='r')
    hc=np.load(D/'cover_h.npy',mmap_mode='r')
    n=256
    w=max(h.shape[1],hc.shape[1])
    assert all(a['hash']==b['hash'] and a['task']==b['task'] for a,b in zip(orig[:n],extra[:n]))
    free=np.array([i for i,r in enumerate(orig) if r['split']=='free'])
    text=orig[:n]+extra[:n]+[orig[i] for i in free]+extra[n:]
    ids=np.arange(n)
    X=torch.zeros((len(text),w,1024))
    X[:n,:h.shape[1]]=torch.from_numpy(h[:n].copy())
    X[n:n*2,:hc.shape[1]]=torch.from_numpy(hc[:n].copy())
    X[2*n:2*n+len(free),:h.shape[1]]=torch.from_numpy(h[free])
    X[2*n+len(free):,:hc.shape[1]]=torch.from_numpy(hc[n:].copy())
    T=np.array([q['head'] for q in text])
    limit=np.array([int(q['hlen']) for q in text])
    length=np.r_[s['lengths'][:n],[int(q['length']) for q in extra[:n]],s['lengths'][free],[int(q['length']) for q in extra[n:]]].astype(int)
    y=np.array([int(q['task']) for q in text]);frame=np.array([int(q['frame']) for q in text])
    pts=np.array([q['split'] for q in text])
    fit={'names':ids,'meaning':ids+n,'mixed':np.where(frame[:n]<2,ids,ids+n)}
    assert set(frame[fit['mixed']])=={0,1}
    res=[];pred=[]
    for arm,ix in fit.items():
        assert len({text[i]['hash'] for i in ix})==128 and len(set(T[ix]))==8
        methods={}
        def linear(key,z):
            methods[key]=LogisticRegression(C=1.,solver='liblinear',random_state=7,max_iter=1000).fit(z[ix],y[ix]).predict(z)
        vectorizer=TfidfVectorizer(ngram_range=(1,3),token_pattern=r"(?u)\b\w+\b").fit(T[ix])
        linear('word_ngrams',vectorizer.transform(T))
        for view,bounds in [('full',length),('head',limit)]:
            mask=torch.arange(w)[None,:]<torch.tensor(bounds)[:,None]
            z=np.stack([X[i,:l].numpy().mean(0) for i,l in enumerate(bounds)]).astype(float)
            linear(view+'_linear',StandardScaler().fit(z[ix]).transform(z))
            W=torch.zeros(1024,2,requires_grad=True)
            batch=X[ix].contiguous()
            scale=batch[mask[ix]].square().mean().sqrt().item()
            opt=torch.optim.Adam([W],lr=0.01)
            def predict(a,m):
                v=(a@W)/scale
                return (v[...,0].masked_fill(~m,-1e4).softmax(1)*v[...,1]).sum(1)
            for _ in range(80):
                loss=F.binary_cross_entropy_with_logits(predict(batch,mask[ix]),torch.tensor(y[ix],dtype=torch.float32))
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():methods[view+'_attention']=(predict(X,mask).numpy()>0).astype(int)
        for key,p in methods.items():
            c=p==y
            a=c[2*n+len(free):].reshape(36,4,2,2)
            assert a.shape==(36,4,2,2)
            res.append(dict(train=arm,method=key,fit=100*c[ix].mean(),free_seen=100*c[pts=='free'].mean(),
                 must=100*a[:,:,0].mean(),impossible=100*a[:,:,1].mean(),balanced=100*a.mean(),
                 both_phrasings=100*a.all(axis=2).mean(),all_four=100*a.all(axis=(2,3)).mean()))
            print(arm,key,*[round(float(v),1) for v in list(res[-1].values())[2:]],flush=True)
        pred.extend(dict(train=arm,query=i,split=q['split'],frame=q['frame'],index=q['index'],task=q['task'],
                       **{key:int(p[i]) for key,p in methods.items()}) for i,q in enumerate(text) if i>=2*n)
    save('coverage_scores.csv',res);save('coverage_choices.csv',pred)
if __name__=='__main__':main()
