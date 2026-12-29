from data import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.covariance import oas
from sklearn.preprocessing import StandardScaler
from scipy.linalg import solve,svd
from sklearn.feature_extraction import DictVectorizer
from src.sigroute.router.router import TBDPENRouter

def context(r,j):
    text=r['head']
    a,b=text.split(r['name'+str(j)],1)
    left=re.findall('[a-z]+',a.lower())[::-1][:3]
    right=re.findall('[a-z]+',b.lower())[:3]
    m={f'{side}{i}{t}':1. for side,tokens in zip('lr',(left,right)) for i,t in enumerate(tokens)}
    m['first']=float(int(r['s'+str(j)])<int(r['s'+str(1-j)]))
    return m

def main():
    meta=list(csv.DictReader((H/'queries.csv').open()))
    part=np.array([r['split'] for r in meta])
    frame=np.array([int(r['frame']) for r in meta])
    y=np.array([int(r['task']) for r in meta])
    assert np.all(y[::2]==0) and np.all(y[1::2]==1)
    tr,aux=part=='train',part=='aux'
    test=~(tr|aux)
    views=np.load(D/'views.npz',allow_pickle=False)
    assert views['tag']==digest(H/'queries.csv') and views['source']==digest(H/'data.py')
    endpoints=list(csv.DictReader((H/'mnli.csv').open()))
    endpoint={(int(q['seed']),q['index']):q for q in endpoints}
    seeds=(7,27,47)
    gold=np.array([r['gold'] for r in meta])
    pred=np.array([[endpoint[s,r['index']]['pred'] if use else '_' for s in seeds] for use,r in zip(test,meta)])
    assert all(endpoint[s,r['index']]['gold']==r['gold'] for r,use in zip(meta,test) if use for s in seeds)
    choices={};geo=[]
    def add(name,decision,needs_spans=False):
        v=np.asarray(decision).astype(int)
        assert v.shape==y.shape and set(v)<={0,1} and name not in choices
        if needs_spans:v[part=='single']=-1
        choices[name]=v
    def lin(X):
        return LogisticRegression(C=1.,solver='liblinear',random_state=7,max_iter=1000).fit(X[tr],y[tr]).predict(X)
    add('fixed',np.zeros(len(meta)))
    add('first',[int(r['s0'])>int(r['s1']) for r in meta],True)
    # Independent baseline for one-name prompts.
    only=np.zeros(len(meta),int);only[part=='single']=[int(q['s0'])<0 for q in meta if q['split']=='single']
    vec=TfidfVectorizer(ngram_range=(1,3),token_pattern=r"(?u)\b\w+\b")
    txt=np.array([q['head'] for q in meta]);vec.fit(txt[tr])
    add('word_ngrams',lin(vec.transform(txt)))
    pairs=[[context(q,j) if q['split']!='single' else {} for q in meta] for j in range(2)]
    vec=DictVectorizer().fit([p[i] for p in pairs for i in np.flatnonzero(tr)])
    loc=vec.transform(pairs[0])-vec.transform(pairs[1])
    add('local_words',lin(loc),True)
    add('local_words_swap',lin(loc-loc[np.arange(len(meta))^1]),True)
    for layer in (0,12,18,24):
        for view in ['all','head','diff']:
            key=view+str(layer); X=views[key].astype(float)
            scaled=StandardScaler().fit(X[tr]).transform(X)
            add(key+'_linear',lin(scaled),view=='diff')
            if layer==24:
                ps=[]
                for seed in seeds:
                    m=MLPClassifier(hidden_layer_sizes=(32,),solver='lbfgs',alpha=1.,random_state=seed,max_iter=500)
                    ps.append(m.fit(scaled[tr],y[tr]).predict_proba(scaled)[:,1])
                add(key+'_mlp',np.mean(ps,0)>.5,view=='diff')
            if view=='diff':
                for fit,mask in [('own',tr),('aux',aux)]:
                    # Positive = criterion 0 plays the requested role. Candidate order is canonical.
                    w=(X[mask]*(1.-2*y[mask,None])).mean(0)
                    score=X@w
                    add(key+'_'+fit,score<0,True)
                    margin=score-score[np.arange(len(meta))^1]
                    add(key+'_'+fit+'_swap',margin<0,True)
            else:
                parts=[X[tr&(y==k)] for k in (0,1)]
                mu=np.stack([x.mean(0) for x in parts])
                gap=mu[0]-mu[1]
                add(key+'_nearest',(X-mu.mean(0))@gap<0)
                if layer in (18,24):
                    cov,_=oas(np.vstack([x-u for x,u in zip(parts,mu)]),assume_centered=True)
                    w=solve(cov,gap,assume_a='pos')
                    add(key+'_maha',(X-mu.mean(0))@w<0)
                    residual=[]
                    for x,u in zip(parts,mu):
                        basis=svd(x-u,full_matrices=False)[2][:32]
                        dx=X-u
                        residual.append(np.sum(dx**2,1)-np.sum((dx@basis.T)**2,1))
                    add(key+'_sub32',np.argmin(residual,axis=0))
                if layer==24:
                    sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
                    for t,x in zip(TASK,parts):sig.add_task(t,x)
                    _,scores=sig._copula_scores(X)
                    assert np.isfinite(scores).all()
                    add(key+'_sig',scores.argmax(1))
            if layer>0:
                # Compare mean paired changes across frame families. No test vector enters a fitted model.
                ref=(X[tr][::2]-X[tr][1::2]).mean(0)
                for split in ['seen','new','alias']:
                    for k in sorted(set(frame[part==split])):
                        z=X[(part==split)&(frame==k)]
                        gaps=z[::2]-z[1::2];g=gaps.mean(0)
                        cos=lambda a,b:(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
                        scatter=np.mean(np.linalg.norm(gaps,axis=1))
                        geo.append(dict(view=key,split=split,frame=k,cos_train=cos(ref,g),coherence=np.linalg.norm(g)/scatter,
                                        avg_shift=scatter,avg_content=np.linalg.norm(z-z.mean(0),axis=1).mean()))
        print('done',layer,flush=True)
    save('geometry.csv',geo)
    save('choices.csv',[dict(query=i,split=r['split'],index=r['index'],frame=r['frame'],task=r['task'],
                                    **{name:c[i] for name,c in choices.items()}) for i,r in enumerate(meta) if test[i]])
    summaries=[];frames=[]
    truth=(gold==np.array(TASK)[y])[:,None]
    for name,v in list(choices.items())+[('correct_route',y)]:
        correct=(v==y)
        response=(pred==np.array(TASK)[v,None])
        hit=(response==truth)
        for split in ['seen','new','alias','single']:
            idx=(part==split)
            if (v[idx]<0).any():continue
            for f in [-1]+sorted(set(frame[idx])):
                a=idx if f==-1 else idx&(frame==f)
                route=correct[a].reshape(-1,2)
                both=hit[a].reshape(-1,2,3).all(1)
                dest=summaries if f==-1 else frames
                dest.append(dict(method=name,split=split,frame=f,n=int(a.sum()),route=100*route.mean(),
                         pair=100*route.all(1).mean(),pair_wrong=100*(~route).all(1).mean(),
                         em=100*hit[a].mean(),both_em=100*both.mean()))
    save('summary.csv',summaries);save('frames.csv',frames)
    for r in summaries:
        if r['split']=='new' and ('24' in r['method'] or 'local' in r['method'] or 'word' in r['method']):
            print(r['method'],*[round(r[k],1) for k in ('route','pair','em')])
if __name__=='__main__':main()
