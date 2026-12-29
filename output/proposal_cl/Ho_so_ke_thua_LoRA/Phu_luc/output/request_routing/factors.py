from data import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

def read(name):return list(csv.DictReader((H/name).open()))
def norm(z):return np.linalg.norm(z,axis=1)
def main():
    rows=read('coverage_queries.csv')[256:]+read('factors_queries.csv')
    data=np.load(D/'factors.npz')
    assert data['tag']==digest(H/'factors_queries.csv')
    assert np.load(D/'cover_tag.npz')['tag']==digest(H/'coverage_queries.csv')
    h=np.load(D/'cover_h.npy',mmap_mode='r')[256:]
    Z={}
    for key,field in [('full','length'),('head','hlen')]:
        mean=np.stack([h[i,:int(r[field])].mean(0) for i,r in enumerate(rows[:576])])
        Z[key]=np.vstack([mean,data[key]]).astype(float)
    text=np.array([r['head'] for r in rows])
    target=np.array([int(r['task']) for r in rows])
    modality=np.array([int(r['split']=='impossible') for r in rows])
    polarity=modality^target
    assert (target.reshape(-1,4)==[0,1,0,1]).all() and (polarity.reshape(-1,4)==[0,1,1,0]).all()
    idx=np.arange(len(rows));old=idx<576;body=idx//16;frame=idx//4%4
    assert len(set(q['hash'] for q in rows))==72
    # Pairs 0,3 both use true/false. Never separate them in the lexical holdout.
    group=np.choose(frame,[0,1,2,0])
    metrics=[];allrows=[];geo=[]
    for key,X in Z.items():
        quad=X.reshape(72,4,4,-1)
        for start,block in [(0,'original'),(36,'fresh')]:
            a=quad[start:start+36]
            for k in range(4):
                A,B,C0,D0=a[:,k].transpose(1,0,2)
                # Ordering is force-positive, force-negative, exclude-negative, exclude-positive.
                u=B-A;v=C0-D0
                mode=(C0+D0-A-B)/4
                sign=(B+C0-A-D0)/4
                interaction=(B+D0-A-C0)/4
                r=norm(interaction)**2/(norm(mode)**2+norm(sign)**2+norm(interaction)**2)
                geo.append(dict(view=key,block=block,frame=k,
                      cosine=np.mean(np.sum(u*v,axis=1)/norm(u)/norm(v)),
                      interaction_pct=100*np.mean(r)))
    for protocol in ['body','word_pair','fresh']:
        if protocol=='fresh':folds=[(old,~old)]
        else:
            folds=[]
            for b in (0,1):
                for g in ([0,1,2] if protocol=='word_pair' else [None]):
                    fit=old&(body%2!=b);test=old&(body%2==b)
                    if g is not None:fit&=group!=g;test&=group==g
                    folds.append((fit,test))
        testall=~old if protocol=='fresh' else old
        assert np.array_equal(np.sum([f[1] for f in folds],0),testall.astype(int))
        for view in ['words','head','full']:
            out={}
            for fit,test in folds:
                assert set(body[fit]).isdisjoint(body[test])
                if view=='words':
                    vec=TfidfVectorizer(ngram_range=(1,3),token_pattern=r"(?u)\b\w+\b").fit(text[fit])
                    X=vec.transform(text).toarray()
                else:X=StandardScaler().fit(Z[view][fit]).transform(Z[view])
                def logistic(y):return LogisticRegression(C=1.,solver='liblinear',random_state=7,max_iter=1000).fit(X[fit],y[fit]).predict(X[test])
                p,q=logistic(modality),logistic(polarity)
                y=target[fit]
                mlp=[]
                for seed in [7,27,47]:
                    m=MLPClassifier(hidden_layer_sizes=(32,),alpha=1.,solver='lbfgs',max_iter=3000,max_fun=60000,random_state=seed)
                    mlp.append(m.fit(X[fit],y).predict_proba(X[test])[:,1])
                result={'mode':p,'sign':q,'factor_rule':p^q,'direct':logistic(target),
                        'poly2':SVC(C=1.,kernel='poly',degree=2,coef0=1,gamma='scale').fit(X[fit],y).predict(X[test]),
                        'mlp':np.mean(mlp,axis=0)>.5}
                for key,v in result.items():out.setdefault(key,np.full(len(rows),-1))[test]=v
            for key,p in out.items():
                y={'mode':modality,'sign':polarity}.get(key,target)
                assert (p[testall]>=0).all()
                for k in [-1,0,1,2,3]:
                    seen=testall if k==-1 else testall&(frame==k)
                    hit=(p[seen]==y[seen]).reshape(-1,4)
                    metrics.append(dict(protocol=protocol,view=view,method=key,frame=k,n=int(seen.sum()),
                             acc=100*hit.mean(),groups=100*hit.all(axis=1).mean()))
            for i in np.flatnonzero(testall):
                allrows.append(dict(protocol=protocol,view=view,index=rows[i]['index'],frame=frame[i],gold=target[i],
                              modality=modality[i],polarity=polarity[i],**{k:v[i] for k,v in out.items()}))
            print(protocol,view,' '.join('%s %.1f/%.1f'%(r['method'],r['acc'],r['groups']) for r in metrics[-30:] if r['frame']==-1),flush=True)
    save('factor_scores.csv',metrics);save('factor_geometry.csv',geo);save('factor_choices.csv',allrows)
if __name__=='__main__':main()
