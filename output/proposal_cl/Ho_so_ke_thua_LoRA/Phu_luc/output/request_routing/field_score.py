from data import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import oas
from sklearn.preprocessing import StandardScaler
from scipy.linalg import solve,svd
from src.sigroute.router.router import TBDPENRouter
import torch
from torch.nn import functional as F
KEYS=['boolq','multirc']
def read(n):return list(csv.DictReader((H/n).open()))

def fit():
    torch.set_num_threads(4)
    rows=read('field_queries.csv')
    a=np.load(D/'field.npz')
    assert a['tag']==digest(H/'field_queries.csv')
    y=np.array([int(r['task']) for r in rows])
    p=np.array([r['split'] for r in rows])
    c=np.array([r['head'] for r in rows])
    vs=np.array([int(r['hlen']) for r in rows])
    hs=torch.from_numpy(a['hs'])
    mask=torch.arange(hs.shape[1])[None,:]<torch.tensor(vs)[:,None]
    out={}
    for train in ['native_train','train']:
        use=p==train
        code='original_' if train=='native_train' else 'matched_'
        assert use.sum()==256 and y[use].sum()==128
        def linear(z):return LogisticRegression(C=1,solver='liblinear',max_iter=1000,random_state=7).fit(z[use],y[use]).predict(z)
        vec=TfidfVectorizer(ngram_range=(1,3),token_pattern=r"(?u)\b\w+\b")
        out[code+'words']=linear(vec.fit(c[use]).transform(c))
        for view in ('full','head'):
            x=a[view].astype(float)
            parts=[x[use&(y==j)] for j in (0,1)]
            u,b=[m.mean(0) for m in parts]
            cov,_=oas(np.vstack([m-m.mean(0) for m in parts]),assume_centered=True)
            out[code+view+'_maha']=((x-(u+b)/2)@solve(cov,u-b,assume_a='pos')<0).astype(int)
            out[code+view+'_linear']=linear(StandardScaler().fit(x[use]).transform(x))
            residual=[]
            for m in parts:
                dx=x-m.mean(0)
                basis=svd(m-m.mean(0),full_matrices=False)[2][:32]
                residual.append(np.sum(dx*dx,1)-np.sum((dx@basis.T)**2,1))
            out[code+view+'_sub32']=np.argmin(residual,axis=0)
            if view=='full':
                router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
                for t,z in zip(KEYS,parts):router.add_task(t,z)
                _,s=router._copula_scores(x)
                assert np.isfinite(s).all()
                out[code+'sig']=s.argmax(1)
        batch=hs[use].contiguous();scale=batch[mask[use]].square().mean().sqrt().item()
        W=torch.zeros(1024,2,requires_grad=True)
        opt=torch.optim.Adam([W],lr=0.01)
        def predict(x,m):
            z=x@W/scale
            return (z[...,0].masked_fill(~m,-1e4).softmax(1)*z[...,1]).sum(1)
        for _ in range(80):
            loss=F.binary_cross_entropy_with_logits(predict(batch,mask[use]),torch.tensor(y[use],dtype=torch.float32))
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():out[code+'head_attention']=(predict(hs,mask).numpy()>0).astype(int)
        print(code,'done',flush=True)
    save('field_choices.csv',[dict(query=i,**{k:v[i] for k,v in out.items()}) for i in np.flatnonzero(np.isin(p,['test','native_test']))])
def report():
    a=read('field_choices.csv');meta=read('field_queries.csv')
    rows=[meta[int(q['query'])] for q in a]
    dy=read('field_decode.csv')
    preds={(q['task'],q['index'],q['prompt'],q['expert']):q for q in dy}
    assert len(preds)==len(rows)*2
    cells=[]
    for r in rows:
        rec=[preds[KEYS[int(r['task'])],r['index'],r['slot'],k] for k in KEYS]
        assert all(q['gold']==r['gold'].lower() for q in rec)
        cells.append([int(q['em']) for q in rec])
    v=np.array(cells)
    y=np.array([int(r['task']) for r in rows])
    choices={k:np.array([int(q[k]) for q in a]) for k in a[0] if k!='query'}
    choices.update(assigned=y,other=1-y,only_boolq=y*0,only_multirc=y*0+1)
    z=np.arange(len(y))
    groups={'native':np.array([r['split']=='native_test' for r in rows]),'combined':np.array([r['split']=='test' for r in rows])}
    for k,vals in [('proposed',['Yes','No']),('frame',['0','1'])]:
        for f in vals:groups[k+f]=np.array([r[k]==f for r in rows])
    out=[]
    for k,idx in groups.items():
        if k!='native':
            grp=[r for r,b in zip(rows,idx) if b]
            assert all(grp[j]['hash']==grp[j+1]['hash'] and grp[j]['task']=='0' and grp[j+1]['task']=='1' and
                       (grp[j]['gold']==grp[j+1]['gold'])==(grp[j]['proposed']=='Yes') for j in range(0,len(grp),2))
        for name,r in choices.items():
            hit=v[z,r][idx];ref=v[z,y][idx]
            rate=(r==y)[idx]
            both=lambda x:100*x.reshape(-1,2).all(1).mean() if k!='native' else ''
            out.append(dict(group=k,method=name,n=idx.sum(),route=100*rate.mean(),both_routes=both(rate),em=100*hit.mean(),
               both_em=both(hit),lost=int((ref>hit).sum()),rescued=int((ref<hit).sum()),any_correct=100*v[idx].max(1).mean(),
               only_assigned=int((ref>v[z,1-y][idx]).sum()),only_other=int((ref<v[z,1-y][idx]).sum())))
    save('field_scores.csv',out)
    for r in out:
        if r['group']=='combined':print(r['method'],*[round(r[k],2) for k in ('route','both_routes','em','both_em','any_correct')])
if __name__=='__main__':
    if '--report' not in sys.argv:fit()
    if '--fit' not in sys.argv:report()
