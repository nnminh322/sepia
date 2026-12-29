from scoring import *
outdir=Path(__file__).resolve().parent
data=load('sgd')
def features(b,j):
    x=load_features('sgd',b)
    with np.load(W/f'sgd_{b}_spans.npz') as c:
        x.update({k:c[k].astype(float) for k in c})
    return {a:normalize(x[n+str(j)]) for a,n in zip('qsupe',['query','system','user','pair','context'])}
def parts(f,tr,te):
    return {l:(x[tr]@x[tr].T,x[te]@x[tr].T) for l,x in f.items()}
def scores(K,view,k,alpha=1.):
    g,h=[sum(v)/len(view) for v in zip(*[K[l] for l in view])]
    labels=np.repeat(np.eye(k),len(g)//k,axis=0)
    return h@solve(g+alpha*np.eye(len(g)),labels,assume_a='pos')
if __name__=='__main__':
    out=[]
    for b,j in [('mini',6),('t5',24),('t5',18)]:
        while not (W/f'sgd_{b}_spans.npz').exists():time.sleep(3)
        f=features(b,j);result=collections.defaultdict(list)
        for seed in seeds:
            labels,y,tr,te=sets('sgd',data,seed);k=len(labels)
            prev=np.array([labels.index(data[i]['prior']) if data[i]['prior'] in labels else -1 for i in te])
            K=parts(f,tr,te)
            for v in ['q','s','u','p','qe','qs','qu','qp','qsu','qsue']:
                pred=scores(K,v,k).argmax(1)
                result[v].append([100*(pred==y[te]).mean(),100*(pred==prev).mean()])
        for v,V in result.items():
            a,p=np.mean(V,0);print(b,j,v,round(a,2),round(p,2),flush=True)
            out.append(dict(model=b,layer=j,view=v,acc=a,prior=p))
    save(str(outdir/'pilot'),out)
