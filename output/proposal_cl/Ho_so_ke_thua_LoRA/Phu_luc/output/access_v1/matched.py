from scoring import *
from itertools import combinations
def run(b):
    x=load_features('sgd',b);suf='24' if b=='t5' else '6';rows=load('sgd');result=[]
    labels,y,tr,te=sets('sgd',rows,7);k=len(labels)
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    for i in te:
        if rows[i]['prior'] in labels:groups[y[i]][labels.index(rows[i]['prior'])].append(i)
    for seed in seeds:
        labels,y,tr,te=sets('sgd',rows,seed)
        rng=np.random.default_rng(seed+1805)
        views={v:x[v+suf] for v in ['full','query','only']}
        train={v:f[tr].reshape(k,-1,f.shape[1]) for v,f in views.items()}
        for t,g in sorted(groups.items()):
            for a,c in combinations(sorted(g),2):
                bank=np.r_[t,rng.choice(np.setdiff1d(np.arange(k),[a,t,c]),5,replace=False),a,c]
                sel=g[a]+g[c]
                for v,f in views.items():
                    sup=train[v][bank];m=sup.mean(1)
                    for rule,s in [('cos',normalize(f[sel])@normalize(m).T),('maha',maha(m,summary(sup[:6])[1],f[sel],dual=True))]:
                        for i,r in enumerate(sel):
                            prev=6 if i<len(g[a]) else 7
                            other=13-prev
                            old=s[i,:6].argmax()
                            win=bank[prev] if s[i,prev]>s[i,old] else bank[old]
                            alt=bank[other] if s[i,other]>s[i,old] else bank[old]
                            result.append(dict(seed=seed,row=r,target=t,left=a,right=c,prior=bank[prev],view=v,rule=rule,before=bank[old],actual=win,control=alt))
        print('matched',b,seed,len(result),flush=True)
    save(f'sgd_{b}_matched',result)
if __name__=='__main__':
    for b in ['mini','t5']:
        while not (W/f'sgd_{b}.npz').exists():time.sleep(3)
        run(b)
