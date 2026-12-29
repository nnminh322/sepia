from score import *
from scipy.linalg import cho_factor,cho_solve
def bank_order(d,labels,seed):
    if d=='super':
        path=ROOT/f'data/t5_configs/gen_script_superni_order{seed}_t5_configs'
        tasks=max([json.loads(p.read_text())['SuperNI'] for p in path.glob('*/test_tasks.json')],key=len)
        order=[labels.index(r['dataset name']) for r in tasks]
        assert sorted(order)==list(range(len(labels)))
        return np.array(order)
    return np.random.default_rng(seed).permutation(len(labels))
def metrics(z):
    means=np.stack([a.mean(0) for a in z])
    scat=[(a-m) for a,m in zip(z,means)]
    return means,scat
def factor(s,n):
    c=s/n
    d=c.shape[0];m=np.trace(c)/d;a=np.mean(c*c);den=(n+1)*(a-m*m/d)
    rho=min(1.,(a+m*m)/den) if den>0 else 1.
    c*=1-rho;c.flat[::d+1]+=rho*m
    return cho_factor(c)
def score(c,mu,q):
    w=cho_solve(c,mu.T)
    return q@w-.5*(mu*w.T).sum(1)
def sequence(d,lab,tr,te,y,x,fit,seed):
    order=bank_order(d,lab,seed)
    groups=[5,10,15] if d=='super' else ([10,25,50,77] if d=='bank' else [10,25,50,100,150])
    a=x['all24']
    means,res=metrics(group(a[tr],y[tr]))
    mu=means[order];z=a[te]
    scatter=np.zeros((a.shape[1],a.shape[1]))
    fixed=cosine(group(a[tr],y[tr]),z)[:,order]
    out=[];start=n=0;last=None
    for end in groups:
        q=np.vstack([res[j] for j in order[start:end]])
        scatter+=q.T@q;n+=len(q)
        c=factor(scatter,n)
        scores=score(c,mu[:end],z)
        if end==len(lab):np.testing.assert_allclose(scores,maha(group(a[tr],y[tr]),z)[:,order],rtol=1e-6,atol=1e-8)
        for method,p in [('cosine',fixed[:,:end]),('maha',scores)]:
            pred=order[p.argmax(1)]
            old=np.isin(y[te],order[:start]);anchor=np.isin(y[te],order[:groups[0]])
            now=np.isin(y[te],order[:end])
            current=pred==y[te]
            if start:
                prev=order[(fixed[:,:start] if method=='cosine' else last).argmax(1)]==y[te]
                held=order[(fixed[:,:end] if method=='cosine' else score(oldcov,mu[:end],z)).argmax(1)]==y[te]
                recalc=order[p[:,:start].argmax(1)]==y[te]
                drift=sum(old&prev&~recalc)
                new=sum(old&prev&recalc&~current)
                assert drift+new==sum(old&prev&~current)
                aux=dict(lost_old_reordering=drift,lost_new_wins=new,recovered=sum(old&~prev&current),lost_if_metric_fixed=sum(old&prev&~held))
            else:aux=dict(lost_old_reordering=0,lost_new_wins=0,recovered=0,lost_if_metric_fixed=0)
            out.append(dict(dataset=d,fit=fit,order=seed,method=method,step=end,anchor_n=sum(anchor),anchor_correct=sum(anchor&current),
                anchor_acc=current[anchor].mean()*100,overall=current[now].mean()*100,old_n=sum(old),**aux))
        oldcov=c;last=scores;start=end
    return out
def challenge(d,lab,tr,te,y,x,seed):
    rng=np.random.default_rng(seed)
    z={k:metrics(group(x[k][tr],y[tr])) for k in ('all0','all18','all24')}
    C=normalize(z['all24'][0]);sim=C@C.T
    out=[]
    for ids in np.array_split(rng.permutation(len(lab)),round(len(lab)/10)):
        rest=np.setdiff1d(np.arange(len(lab)),ids)
        chosen={}
        for j in ids:
            near=rest[sim[j,rest].argmax()]
            chosen[j]=(near,rng.choice(rest[rest!=near]))
        for k,(m,r) in z.items():
            s=np.vstack([r[i] for i in ids])
            c=factor(s.T@s,len(s))
            b=score(c,m,x[k][te])
            oldpred=ids[b[:,ids].argmax(1)]
            for j,(near,ran) in chosen.items():
                for desc,h in [('near',near),('random',ran)]:
                    cand=np.append(ids,h)
                    ix=y[te]==j;iy=y[te]==h
                    guess=cand[b[:,cand].argmax(1)]
                    out.append(dict(dataset=d,seed=seed,feature=k,task=lab[j],rule=desc,added=lab[h],cos=sim[j,h],n_old=len(ids),
                        before=sum(oldpred[ix]==j),after=sum(guess[ix]==j),new_correct=sum(guess[iy]==h),n=sum(ix)))
    return out
def main():
    streams=[];challenges=[];few=[]
    for d in ('super','bank','clinc'):
        rows,x=data(d)
        for fit in (['native','body'] if d=='super' else ['native']):
            lab,y,tr,te=indices(rows,fit)
            te=np.array([i for i in te if rows[i]['view']==fit])
            for seed in ([1,2] if d=='super' else [7,27,47]):
                streams+=sequence(d,lab,tr,te,y,x,fit,seed)
                if d=='super':continue
                rng=np.random.default_rng(seed)
                for k in ['all0','all12','all18','all24']:
                    rng=np.random.default_rng(seed)
                    parts=[a[rng.choice(len(a),16,replace=False)] for a in group(x[k][tr],y[tr])]
                    pred=maha(parts,x[k][te]).argmax(1)
                    few.append(dict(dataset=d,seed=seed,feature=k,correct=sum(pred==y[te]),n=len(te),acc=100*np.mean(pred==y[te])))
                challenges+=challenge(d,lab,tr,te,y,x,seed)
                print(d,seed,flush=True)
    save('streams',streams);save('challenge',challenges);save('few',few)
if __name__=='__main__':main()
