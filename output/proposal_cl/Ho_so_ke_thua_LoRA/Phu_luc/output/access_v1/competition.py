from scoring import *
def run(b):
    x=load_features('sgd',b);last='24' if b=='t5' else '6'
    rows=load('sgd')
    out=[]
    for seed in seeds:
        labels,y,tr,te=sets('sgd',rows,seed)
        k=len(labels);rng=np.random.default_rng(819+seed)
        pairs=collections.defaultdict(list)
        for i in te:
            p=rows[i]['prior']
            if p in labels:pairs[y[i],labels.index(p)].append(i)
        views={key:x[key+last] for key in ('full','query','only')}
        a={key:f[tr].reshape(k,-1,f.shape[1]) for key,f in views.items()}
        for m,((target,prev),sel) in enumerate(sorted(pairs.items())):
            assert target!=prev
            rest=np.setdiff1d(np.arange(k),[target,prev])
            for rep in range(5):
                other=rng.choice(rest,6,replace=False)
                bank=np.r_[target,other[:5],prev,other[5]]
                for key,f in views.items():
                    mu,r=summary(a[key][bank[:6]])
                    centers=a[key][bank].mean(1)
                    s=maha(centers,r,f[sel],dual=True)
                    if m==0 and rep==0:np.testing.assert_allclose(s,maha(centers,r,f[sel]),rtol=1e-6,atol=1e-7)
                    for rule,v in [('maha',s),('cos',normalize(f[sel])@normalize(centers).T)]:
                        before=v[:,:6].argmax(1)
                        pred_prev=v[:,:7].argmax(1)
                        pred_rand=np.where(v[:,7]>v[:,:6].max(1),7,before)
                        out.extend(dict(seed=seed,rep=rep,row=i,feature=key,rule=rule,gold=target,rival=prev,random=other[5],
                            before=bank[before[j]],after_prior=bank[pred_prev[j]],after_random=bank[pred_rand[j]]) for j,i in enumerate(sel))
        print(b,seed,len(out),flush=True)
    save('sgd_'+b+'_competition',out)
if __name__=='__main__':
    for b in ('mini','t5'):
        while not (W/f'sgd_{b}.npz').exists():time.sleep(2)
        run(b)
