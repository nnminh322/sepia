from data import *
import torch
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import oas
from scipy.linalg import solve
from src.sigroute.router.router import TBDPENRouter

def main():
    torch.set_num_threads(4)
    meta=list(csv.DictReader((H/'stress_queries.csv').open()))
    tag=np.load(D/'stress.npz')
    assert digest(H/'stress_queries.csv')==tag['tag'] and digest(H/'stress_encode.py')==tag['source']
    h=np.load(D/'tokens.npy',mmap_mode='c')
    part=np.array([q['split'] for q in meta])
    y=np.array([int(q['task']) for q in meta]);tr=part=='train';n=int(tr.sum())
    assert tr[:n].all() and n==256 and (y[::2]==0).all() and (y[1::2]==1).all()
    lengths=tag['lengths'];heads=np.array([int(q['hlen']) for q in meta])
    x=torch.from_numpy(h)
    results={}
    can_pair=~np.isin(part,['free','one'])
    def add(k,r,paired=False):
        c=np.array(r).astype(int); assert c.shape==y.shape
        if paired:c[~can_pair]=-1
        results[k]=c
    def fit(z,raw=False):
        v=z if raw else StandardScaler().fit(z[:n]).transform(z)
        return LogisticRegression(C=1.,solver='liblinear',random_state=7,max_iter=1000).fit(v[:n],y[:n]).predict(v)
    add('first',[(int(q['s1'])<int(q['s0'])) for q in meta],True)
    txt=[q['head'] for q in meta]
    add('ngrams',fit(TfidfVectorizer(ngram_range=(1,3),token_pattern=r"(?u)\b\w+\b").fit(txt[:n]).transform(txt),True))
    diff=np.zeros((len(y),1024),float)
    for i,r in enumerate(meta):
        if can_pair[i]:
            for j in (0,1):
                a,b=int(r[f's{j}']),int(r[f'e{j}'])
                assert 0<=a<b<=heads[i]
                diff[i]+=(1-2*j)*h[i,a:b].mean(0)
    add('span_linear',fit(diff),True)
    w=(diff[:n]*(1-2*y[:n,None])).mean(0)
    add('span_direction',diff@w<0,True)
    v=diff@w
    add('span_direction_swap',(v-v[np.arange(len(v))^1])<0,True)
    # Supervision selects the requested phrase only in the training examples.
    pos=torch.zeros(n,h.shape[1])
    for i,r in enumerate(meta[:n]):
        a,b=int(r['s'+r['task']]),int(r['e'+r['task']])
        pos[i,a:b]=1./(b-a)
    for key,widths in [('full',lengths),('head',heads)]:
        z=np.stack([h[i,:l].mean(0) for i,l in enumerate(widths)]).astype(float)
        add(key+'_linear',fit(z))
        a,b=z[:n:2],z[1:n:2]
        cov,_=oas(np.vstack([a-a.mean(0),b-b.mean(0)]),assume_centered=True)
        add(key+'_maha',(z-z[:n].mean(0))@solve(cov,a.mean(0)-b.mean(0),assume_a='pos')<0)
        if key=='full':
            sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
            for t,zz in zip(TASK,(a,b)):sig.add_task(t,zz)
            _,ss=sig._copula_scores(z)
            assert np.isfinite(ss).all()
            add('sig',ss.argmax(1))
        mask=(torch.arange(h.shape[1])[None,:]<torch.tensor(widths)[:,None])
        scale=x[:n][mask[:n]].square().mean().sqrt().item()
        train=x[:n].contiguous().view(-1,1024)
        for span in [False,True]:
            # Two linear functionals on each token. First gives pooling weight, second task evidence.
            W=torch.zeros(1024,2,requires_grad=True)
            opt=torch.optim.Adam([W],lr=0.01)
            for step in range(80):
                v=(train@W/scale).view(n,-1,2)
                g=v[...,0].masked_fill(~mask[:n],-1e4)
                logit=(torch.softmax(g,1)*v[...,1]).sum(1)
                loss=F.binary_cross_entropy_with_logits(logit,torch.tensor(y[:n],dtype=torch.float32))
                if span:loss=loss-(pos*torch.log_softmax(g,1)).sum(1).mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                scores=(x@W)/scale
                att=scores[...,0].masked_fill(~mask,-1e4).softmax(1)
                logits=(att*scores[...,1]).sum(1)
                assert torch.isfinite(logits).all()
                name=key+('_train_spans' if span else '_attention')
                add(name,logits.numpy()>0)
                print(name,'train',float((results[name][:n]==y[:n]).mean()),flush=True)
    save('stress_choices.csv',[dict(query=i,split=r['split'],index=r['index'],frame=r['frame'],task=r['task'],
                                **{name:c[i] for name,c in results.items()}) for i,r in enumerate(meta) if i>=n])
    out=[]
    frame=np.array([int(q['frame']) for q in meta])
    for key,v in results.items():
        line=[]
        for p in ('repeat','scope','index','one','free'):
            m=part==p
            if (v[m]<0).any():continue
            for k in [-1]+sorted(set(frame[m])):
                b=m if k<0 else m&(frame==k)
                c=(v[b]==y[b]).reshape(-1,2)
                out.append(dict(method=key,split=p,frame=k,n=int(b.sum()),route=100*c.mean(),pair=100*c.all(1).mean()))
                if k==-1:line.append(round(100*c.mean(),2))
        print(key,line,flush=True)
    save('stress_scores.csv',out)
if __name__=='__main__':main()
