"""Fit the reference router and four controls on the same cached training vectors."""
from design import *
from src.sigroute.router.router import TBDPENRouter
from scipy.linalg import cho_factor,cho_solve
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import time
def parameters(x,groups):
    _,idx=np.unique(groups,return_inverse=True)
    mu=np.array([x[idx==k].mean(0) for k in range(idx.max()+1)])
    z=x-mu[idx]
    return mu,z.T@z

def discriminant(pieces):
    scatter=sum(r[1] for r in pieces)
    m=np.vstack([r[0] for r in pieces])
    W=cho_solve(cho_factor(scatter),m.T)
    return W,-.5*(m*W.T).sum(1),np.repeat(np.arange(len(pieces)),[len(t[0]) for t in pieces])

def classify(z,model):
    w,offset,owners=model
    return owners[(z@w+offset).argmax(1)]

def train():
    sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    pieces={name:[] for name in ['maha','multi','label']}
    for t in ORDER:
        x=train_cache(t).astype(float)
        stats=sig.add_task(t,x)
        groups=KMeans(n_clusters=5,n_init=10,random_state=7).fit_predict(x)
        labels=[row['output'] for row in split(t,'train')['Instances']]
        assert len(x)==len(labels)
        for key,g in [('maha',np.zeros(len(x))),('multi',groups),('label',labels)]:
            pieces[key].append(parameters(x,g))
        assert np.array_equal(pieces['multi'][-1][0],np.array([c.mu for c in stats.components]))
        print('fit',t,flush=True)
    return sig,{key:discriminant(vals) for key,vals in pieces.items()}
def route(sig,models,z,samples):
    r0,r8=sig._copula_scores(z)
    result={name:classify(z,m) for name,m in models.items()}
    result.update(sig=r8.argmax(1),rank0=r0.argmax(1))
    # Lexical control using only the first line of a query and the train instructions.
    defs=[]
    for t in ORDER:
        h=split(t,'train')['Definition']
        defs.append(h[0].strip() if h else '')
    vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    h=vec.fit_transform(defs)
    q=vec.transform([r[4].partition('\n')[0] for r in samples])
    sim=(q@h.T).toarray()
    result['header']=np.where(sim.max(1)==0,ORDER.index('copa'),sim.argmax(1))
    out=[]
    for i,(t,j,k,_,_) in enumerate(samples):
        if k=='alignment':continue
        out.append(dict(task=t,index=j,prompt=k,**{name:ORDER[pred[i]] for name,pred in result.items()}))
    save('routes.csv',out)
    for kind in ['original','pair_original','A','B','shared']:
        sub=[r for r in out if (r['task'] in OTHER and r['prompt']=='original' if kind=='pair_original' else r['prompt']==kind)]
        print(kind,len(sub),{key:sum(r[key]!=r['task'] for r in sub) for key in result},flush=True)
if __name__=='__main__':
    verify()
    sig,models=train()
    started=time.time()
    while not (TMP/'emb.npy').exists():
        if time.time()-started>1300:sys.exit('Embeddings not ready')
        time.sleep(2)
    z=np.load(TMP/'emb.npy',allow_pickle=False).astype(float)
    samples=instances()
    assert z.shape==(len(samples),1024) and np.isfinite(z).all()
    route(sig,models,z,samples)
