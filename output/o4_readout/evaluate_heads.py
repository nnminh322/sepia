"""Check training artefacts, reconstruct paired predictions and compute macro gaps."""
from shared import *
from train_heads import VARIANTS,features,logits,nll,folds_for

DATA=load(OUT/'design.json')
TAG=digest(OUT/'design.json')
METHODS=('old7','old43','greedy7','base')
NAMES=('L1','L2','L3','L4','L4_greedy','scores','linear')
EPS=1e-9

def unpack(t,src):
    file=keypath(t,src)
    head=OUT/'heads'/file.name
    with np.load(file) as a,np.load(head) as w:
        assert a['design'].item()==w['design'].item()==TAG and w['input_hash'].item()==digest(file)
        assert list(a['labels'])==order_labels(t)==list(w['labels'])
        assert list(w['seeds'])==DATA['seeds']
        rows=v.D['tasks'][t]['rows']
        labels=order_labels(t)
        assert a['h'].shape==(len(rows),1024) and a['z'].shape==(len(rows),len(labels))
        assert list(a['idx'])==[r['index'] for r in rows]
        old=refrows(DATA,t,src)
        assert all(r['sha256']==a['ckpt'].item() for r in old)
        y=np.array([labels.index(r['gold']) for r in rows])
        z=a['z'][128:]
        assert all(labels[k]==r['forced'] for k,r in zip(z.argmax(axis=1),old))
        err=float(np.max(abs(z[np.arange(len(z)),y[128:]].astype(float)-np.array([float(r['gold_logp']) for r in old]))))
        assert err<1e-4
        for q,seed in enumerate(DATA['seeds']):
            np.testing.assert_array_equal(w['folds'][q],folds_for(y[:128],seed))
        # Save label predictions so the final aggregation can be independently rechecked.
        hist=[]; ev=[]; variants={}
        for name in VARIANTS:
            x,o=features(a,name)
            cv=w[name+'_cv']; chosen=w[name+'_choice']
            matrix=w[name+'_weights']
            assert matrix.shape==(3,x.shape[1]+1,len(labels))
            assert cv.shape==(3,len(DATA['grid'])) and np.allclose(cv[:,0],nll(o[:128],y[:128]).mean())
            assert np.isfinite(cv).all() and np.isfinite(matrix).all()
            assert np.array_equal(cv.argmin(axis=1),chosen)
            assert np.max(w[name+'_error'])<2e-6
            guesses=[]
            for j,seed in enumerate(DATA['seeds']):
                ix=int(chosen[j]); coef=matrix[j]
                if ix==0:assert np.count_nonzero(coef)==0
                zz=logits(x[128:],o[128:],coef)
                pred=zz.argmax(axis=1)
                guesses.append(pred)
                ev.append(dict(task=t,source=src,seed=seed,variant=name,params=coef.size,
                      penalty=DATA['grid'][ix] if ix else 'off',cv_nll=cv[j,ix],cv_off=cv[j,0],
                      grad_max=w[name+'_error'][j],delta_logp_max=err,test_em=np.mean(pred==y[128:])*100,
                      **{f'cv_{k}':val for k,val in enumerate(cv[j])}))
            variants[name]=np.stack(guesses)
        new=[refrows(DATA,t,'new'+str(s)) for s in DATA['seeds']]
        matrices=[]
        for j,seed in enumerate(DATA['seeds']):
            preds=[]
            for i,(r,u) in enumerate(zip(old,new[j])):
                assert r['group']==u['group']==rows[128+i]['group'] and r['gold']==u['gold']==rows[128+i]['gold']
                vals=[int(r['em']),int(r['forced_em']),int(variants['residual'][j,i]==y[128+i]),
                      int(u['forced_em']),int(u['em']),int(variants['scores'][j,i]==y[128+i]),int(variants['linear'][j,i]==y[128+i])]
                hist.append(dict(task=t,source=src,seed=seed,index=r['index'],group=r['group'],gold=r['gold'],greedy_old=r['pred'],
                     forced_old=r['forced'],forced_new=u['forced'],greedy_new=u['pred'],
                     **{k:labels[b[j,i]] for k,b in variants.items()},**{k+'_ok':v for k,v in zip(NAMES,vals)}))
                preds.append(vals)
            matrices.append(preds)
        return np.asarray(matrices,dtype=np.float64),hist,ev

def pct(y):return float(100*np.mean(y))
def ratio(benefit,gap):return 100*benefit/gap if gap>EPS else ''
def numbers(x):
    q={k:pct(x[...,i]) for i,k in enumerate(NAMES)}
    a,b,c,d=(q[k] for k in NAMES[:4])
    q.update(gap_before=d-b,readout_gain=c-b,remaining=d-c,closed_pct=ratio(c-b,d-b),
             total_closed_pct=ratio(c-a,d-a),format_gain=b-a,score_gain=q['scores']-b,linear_gain=q['linear']-b)
    return q

def resample(x,rng,seeds):
    # x has shape 3 x n_examples x n_metrics. A case remains paired across methods and seeds.
    size,n=seeds.shape[0],x.shape[1]
    out=[]
    for start in range(0,size,400):
        sk=seeds[start:start+400];b=len(sk)
        ck=rng.multinomial(n,[1/n]*n,size=b)/n
        means=(ck@x.transpose(1,0,2).reshape(n,-1)).reshape(b,3,-1)
        out.append(np.einsum('bi,bij->bj',sk,means)*100)
    return np.concatenate(out)
def interval(a):
    q=np.quantile(a,[.025,.975]);return float(q[0]),float(q[1])
def confidence(b):
    p={}
    for name,x in [('readout_gain',b[:,2]-b[:,1]),('remaining',b[:,3]-b[:,2]),('old_head_minus_base',b[:,2]-b[:,-1])]:
        p[name+'_lo'],p[name+'_hi']=interval(x)
    return p
def fold_tasks(all_x,model,keys):
    return np.stack([all_x[t,model].mean(axis=1) for t in keys])
def collect(partial=False):
    assert lock()==DATA
    x={}; fits=[]; audit_rows=[]
    ts=[]
    for t in v.ORDER:
        mapping=views(DATA,t)
        if partial and not all((OUT/'heads'/keypath(t,s).name).exists() for s in mapping.values()):continue
        ts.append(t)
        for src in dict.fromkeys(mapping.values()):
            q,h,e=unpack(t,src)
            for name,s in mapping.items():
                if src==s:x[t,name]=q
            fits+=e
            audit_rows.append(dict(task=t,source=src,feature=digest(keypath(t,src)),head=digest(OUT/'heads'/keypath(t,src).name),
                        n=len(h)//3,params=e[0]['params'],err=e[0]['delta_logp_max']))
            if not partial:save('detail/'+t+'__'+src+'.csv',h)
        m='base' if t=='mnli' else 'old7'
        print(t,m,*(round(y,3) for y in 100*x[t,m].mean(axis=(0,1))),flush=True)
    if partial:return
    assert len(ts)==15 and len(fits)==468 and len(audit_rows)==52
    save('fits.csv',fits);save('checks.csv',audit_rows)
    per_task=[];per_seed=[];summary=[];seed_means=[]
    for m in METHODS:
        rng=np.random.default_rng(920117)
        w=rng.multinomial(3,[1/3]*3,size=20000)/3.
        boot=[]
        for t in v.ORDER[1:]+(['mnli'] if m=='base' else []):
            a=x[t,m];base=x[t,'base'][:,:,2:3]
            extra=np.concatenate([a,base],axis=2)
            b=resample(extra,rng,w)
            source=views(DATA,t)[m]
            group=dict(task=t,source=source,selector=m,n=a.shape[1],params=1025*len(order_labels(t)))
            z=numbers(a)
            per_task.append(dict(**group,**z,base_head=pct(base),old_head_minus_base=z['L3']-pct(base),
                                 **confidence(b),l3_better_seeds=int((a[:,:,2].sum(axis=1)>a[:,:,1].sum(axis=1)).sum()),
                                 fixed=int(((a[:,:,1]==0)&(a[:,:,2]==1)).sum()),lost=int(((a[:,:,1]==1)&(a[:,:,2]==0)).sum())))
            for j,seed in enumerate(DATA['seeds']):
                per_seed.append(dict(**group,seed=seed,**numbers(a[j]),base_head=pct(base[j])))
            if t!='mnli':boot.append(b)
        macro=np.mean(boot,axis=0)
        data=fold_tasks(x,m,v.ORDER[1:])
        p=numbers(data)
        diff=100*(data[:,:,3]-data[:,:,1]).mean(axis=1)
        gains=100*(data[:,:,2]-data[:,:,1]).mean(axis=1)
        sel=diff>EPS
        baseavg=pct(fold_tasks(x,'base',v.ORDER[1:])[:,:,2])
        denom=macro[:,3]-macro[:,1];positive=denom>EPS
        quot_lo,quot_hi=interval(100*(macro[positive,2]-macro[positive,1])/denom[positive])
        summary.append(dict(selector=m,**p,**confidence(macro),base_head=baseavg,old_head_minus_base=p['L3']-baseavg,
                 ratio_lo=quot_lo,ratio_hi=quot_hi,positive_replicates=int(positive.sum()),
                 n_positive=int(sel.sum()),pos_gap=diff[sel].mean(),pos_gain=gains[sel].mean(),
                 pos_closed=ratio(gains[sel].mean(),diff[sel].mean()),n_gain=int((gains>EPS).sum()),
                 n_losses=int((gains< -EPS).sum()),n_near=int((diff-gains<=2+EPS).sum()),
                 n_reached=int((diff-gains<=EPS).sum()),n_reached_from_below=int(((diff-gains<=EPS)&sel).sum()),
                 n_positive_near=int(((diff-gains<=2+EPS)&sel).sum()),n_regressed=int(((diff-gains>EPS)&~sel).sum())))
        for j,seed in enumerate(DATA['seeds']):
            seed_means.append(dict(selector=m,seed=seed,**numbers(data[:,j,:])))
    save('by_task.csv',per_task);save('by_seed.csv',per_seed);save('macro.csv',summary);save('macro_seeds.csv',seed_means)
    print('Verified',len(fits),'fitted heads across',len(audit_rows),'source-target groups')
    print(summary[0])
if __name__=='__main__':collect('--partial' in sys.argv)
