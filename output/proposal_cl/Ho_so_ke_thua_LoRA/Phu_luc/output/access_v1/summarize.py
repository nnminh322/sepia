from base import *
def by(seq,*cols):
    out=collections.defaultdict(list)
    for q in seq:out[tuple(q[k] for k in cols)].append(q)
    return out
def ci(effects,ids):
    # Per-evaluation-item differences averaged over support sets (and bank draws).
    groups=np.unique(ids,return_inverse=True)[1]
    sums=np.bincount(groups,weights=effects);n=np.bincount(groups)
    rng=np.random.default_rng(1765)
    draws=[]
    for _ in range(40):
        j=rng.integers(len(n),size=(250,len(n)))
        draws.append(sums[j].sum(1)/n[j].sum(1))
    lo,hi=np.percentile(np.concatenate(draws),[2.5,97.5])
    return dict(n=len(ids),clusters=len(n),diff=np.mean(effects),lo=lo,hi=hi)
def pooling(d,b):
    rows=load(d);lb,y,tr,te=sets(d,rows,7);last='24' if b=='t5' else '6'
    pred=read(f'{d}_{b}_pred')
    g=np.array([r['group'] for r in rows])[te]
    prior=np.array([lb.index(r['prior']) if r['prior'] in lb else -1 for r in rows])[te]
    train={norm(r['q']) for r in rows if r['split']=='support'}
    novelty=np.array([norm(rows[i]['q']) not in train for i in te])
    variants=[('all',np.ones(len(te),bool))]
    if d in ('sgd','quail'):variants+=[('unique_query',novelty)]
    if d=='sgd':variants.append(('eligible',prior>=0))
    if d=='trace':variants+=[('numglue',np.array([lb[j].startswith('NumGLUE') for j in y[te]])),('no_cstance',np.array([lb[j]!='C-STANCE' for j in y[te]]))]
    assert [int(q['row']) for q in pred]==list(te)*5
    assert [int(q['gold']) for q in pred]==list(y[te])*5
    cols=list(pred[0])[3:]
    P={k:np.array([int(q[k]) for q in pred]).reshape(5,-1) for k in cols}
    for sub,ix in variants:
        meta=dict(dataset=d,encoder=b,subset=sub)
        for k,p in P.items():
            correct=100*(p[:,ix]==y[te[ix]]).mean(1)
            totals.append(dict(**meta,method=k,n=sum(ix),mean=correct.mean(),sd=correct.std(ddof=1),first=correct[0]))
            if sub=='all':
                for j,t in enumerate(lb):
                    a=y[te]==j;v=100*(p[:,a]==j).mean(1)
                    per.append(dict(**meta,method=k,label=t,n=sum(a),mean=v.mean(),sd=v.std(ddof=1)))
        if d in ('sgd','quail'):
            for first,second in [('query','full'),('query','only'),('only','full')]:
                diff=100*((P['maha_'+first+last]==y[te]).astype(float)-(P['maha_'+second+last]==y[te])).mean(0)
                contrasts.append(dict(**meta,contrast=first+'-'+second,**ci(diff[ix],g[ix])))
        if sub=='eligible':
            with np.load(W/f'sgd_{b}_logits.npz') as pack:
                for v in ('full','query','only','context'):
                    key='maha_'+v+last
                    s=np.stack([pack[f'{seed}_{key}'][:, :] for seed in seeds])
                    assert np.array_equal(s.argmax(2),P[key])
                    hit=P[key][:,ix]==prior[ix]
                    masked=s[:,ix,:].copy()
                    masked[:,np.arange(sum(ix)),prior[ix]]=-np.inf
                    gain=((masked.argmax(2)==y[te[ix]])&hit).astype(float).mean(0)*100
                    prior_data.append(dict(encoder=b,view=v,sent_prior=100*hit.mean(),**ci(gain,g[ix])))
def banks(b):
    rows=load('sgd')
    for (rule,v),rr in by(read(f'sgd_{b}_competition'),'rule','feature').items():
        agg=by(rr,'row');ids=[];vals=[]
        for (i,),sub in agg.items():
            assert len(sub)==25
            x=np.mean([[q[k]==q['gold'] for k in ('before','after_prior','after_random')] for q in sub],0)*100
            assert x[0]>=max(x[1:])
            ids.append(rows[int(i)]['group']);vals.append(x)
        a=np.stack(vals)
        bank.append(dict(encoder=b,rule=rule,view=v,before=a[:,0].mean(),prior=a[:,1].mean(),random=a[:,2].mean(),
                         **ci(a[:,2]-a[:,1],ids)))
def matched_test(b):
    for (rule,v),rr in by(read(f'sgd_{b}_matched'),'rule','view').items():
        ts=[];n=0
        for (t,),ss in by(rr,'target').items():
            pairs=[]
            for _,gg in by(ss,'left','right').items():
                halves=by(gg,'prior')
                assert len(halves)==2
                a=np.mean([np.mean([[q[k]==t for k in ('before','actual','control')] for q in vv],0) for vv in halves.values()],0)*100
                pairs.append(a)
            ts.append(np.mean(pairs,0));n+=len(pairs)
        v1=np.array(ts);gap=v1[:,2]-v1[:,1]
        loo=(gap.sum()-gap)/(len(gap)-1)
        matched.append(dict(encoder=b,rule=rule,view=v,targets=len(ts),pairs=n,before=v1[:,0].mean(),actual=v1[:,1].mean(),
             control=v1[:,2].mean(),gap=gap.mean(),loo_min=loo.min(),loo_max=loo.max()))
def traj(d,b):
    for (feat,),seq in by(read(f'{d}_{b}_steps'),'feature').items():
        z=list(by(seq,'step').values())
        assert len(z)==3
        a=[np.mean([float(q['anchor']) for q in stage]) for stage in z]
        tot=sum(int(q['old']) for q in seq)
        rates={k:100*sum(int(q[k]) for q in seq)/tot for k in ('lost_reorder','lost_new','regained','lost_frozen')}
        steps.append(dict(dataset=d,encoder=b,feature=feat,first=a[0],middle=a[1],final=a[2],drop=a[0]-a[2],**rates))
if __name__=='__main__':
    totals=[];per=[];bank=[];contrasts=[];prior_data=[];steps=[];matched=[]
    for b in ['mini','t5']:
        for d in datasets:
            pooling(d,b);traj(d,b)
        banks(b);matched_test(b)
    matched_test("reverse")
    for name,values in [('scores',totals),('per_id',per),('paired',contrasts),('prior',prior_data),('competition',bank),('matched',matched),('trajectories',steps)]:save(name,values)
