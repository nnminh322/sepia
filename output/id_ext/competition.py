from score import *
from stream import metrics,factor,score
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
def test(d):
    rows,x=data(d)
    labels,y,tr,te=indices(rows,'seen')
    ix=np.array([i for i in te if rows[i]['view']=='new'])
    target=y[ix];alt=np.array([labels.index(rows[i]['other']) for i in ix])
    assert not (target==alt).any()
    ids=np.arange(len(labels));summary=[];details=[];neural=[]
    for k in ('all24','head24'):
        a=x[k];means,res=metrics(group(a[tr],y[tr]))
        scat=[v.T@v for v in res]
        oldset={};newset={}
        for size,out in [(3,oldset),(4,newset)]:
            for key in combinations(ids,size):
                c=factor(sum(scat[j] for j in key),sum(len(res[j]) for j in key))
                out[key]=score(c,means,a[ix])
        store=collections.defaultdict(list)
        for key,b in oldset.items():
            bank=np.array(key)
            use=np.isin(target,bank)&~np.isin(alt,bank)
            pred=bank[b[:,bank].argmax(1)]
            for j in np.setdiff1d(ids,bank):
                enlarged=np.append(bank,j)
                for rule,table in [('fixed',b),('updated',newset[tuple(sorted(enlarged))])]:
                    after=enlarged[table[:,enlarged].argmax(1)]
                    for cond,mask in [('named',use&(alt==j)),('unmentioned',use&(alt!=j))]:
                        for i in np.flatnonzero(mask):
                            store[rule,cond,i].append([pred[i]==target[i],after[i]==target[i],
                                pred[i]==target[i] and after[i]!=target[i],pred[i]!=target[i] and after[i]==target[i],after[i]==j])
        fields=['before','after','lost','recovered','added_wins']
        for rule in ('fixed','updated'):
            for cond in ('named','unmentioned'):
                vals=np.array([store[rule,cond,i] for i in range(len(ix))],float)
                assert vals.ndim==3
                mean=100*vals.mean(1)
                assert np.allclose(mean[:,0]-mean[:,1],mean[:,2]-mean[:,3])
                meta=dict(dataset=d,feature=k,metric=rule,competitor=cond,configs_per_query=vals.shape[1])
                summary.append(dict(**meta,n=len(ix),**dict(zip(fields,mean.mean(0)))))
                details.extend(dict(**meta,row=i,**dict(zip(fields,u))) for i,u in zip(ix,mean))
        print(d,k,'competition done',flush=True)
        scale=StandardScaler().fit(a[tr])
        for seed in (7,27,47):
            m=MLPClassifier(hidden_layer_sizes=(32,),solver='lbfgs',alpha=1.,random_state=seed,max_iter=1500)
            m.fit(scale.transform(a[tr]),y[tr])
            ok=m.predict(scale.transform(a[ix]))==target
            neural.append(dict(dataset=d,feature=k,seed=seed,n=len(ix),iterations=m.n_iter_,acc=100*ok.mean(),pair=100*(ok[::2]&ok[1::2]).mean()))
    save(d+'_competition',summary);save(d+'_competition_rows',details);save(d+'_mlp',neural)
if __name__=='__main__':
    for name in ['wnut','mams']:test(name)
