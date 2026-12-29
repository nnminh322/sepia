from core import *
allmethods=['local','window','fixed','online','replay','group','extra','singlebias','single','bias','admit','shared','class','stack']
def arrays(b):
    for sd in seeds:
        with np.load(O/f'{b}_{sd}.npz') as z:
            p=dict(zip(z['keys'],z['preds']))
        for alpha in [1.,.1]:
            for order in seeds:
                ids,tr,extra=layout(sd,order)
                yield sd,order,alpha,ids,{k[len(f'{alpha}_{order}_'):]:v for k,v in p.items() if k.startswith(f'{alpha}_{order}_')}
def collect():
    steps=[];totals=[];pair=[];taskrows=[]
    # One shared set of resampled test dialogues for every paired contrast.
    rng=np.random.default_rng(1729);ng=groups.max()+1
    draws=rng.multinomial(ng,np.full(ng,1/ng),size=5000).astype(float)
    for b in ['t5','mini']:
        acc=collections.defaultdict(list)
        for sd,order,alpha,ids,p in arrays(b):
            anchor=np.isin(gold,ids[:8]);later=~anchor
            static={m:p['24_'+m]==gold for m in allmethods}
            base=dict(model=b,alpha=alpha,seed=sd,order=order)
            for m in allmethods:
                avg=static['fixed'];end=static[m];on=static['online']
                held=p['24_'+m+'_8']==gold;start=p['8_'+m]==gold
                assert not np.any(end&anchor&~held)
                dct=dict(acc=end,**{'first':end&~g,'seen':end&g},old8=start,old24=end&anchor,later=end&later,held8=held,
                         displaced=held&~end,lost=start&~end,recovered=end&~start&anchor,
                         vs_fixed=end*1.-avg,vs_online=end*1.-on,rescued=end&~avg,harmed=~end&avg)
                den={k:np.ones_like(gold) for k in dct}
                den.update(first=~g,seen=g,old8=anchor,old24=anchor,later=later,held8=anchor,displaced=anchor,lost=anchor,recovered=anchor)
                for name in ['incoming','prev','prev_held','incident_loss','prev_before','prev_lost','prev_rec','now']:
                    dct[name]=np.zeros(len(gold));den[name]=np.zeros(len(gold))
                for k in range(9,25):
                    before=p[f'{k-1}_{m}']==gold
                    name=f'{k}_{m}'
                    curr=p[name]==gold;minus=p[name+'_minus']==gold
                    new=gold==ids[k-1];old=np.isin(gold,ids[:k-1]);active=old|new
                    assert (p[name][~active]==-1).all() and (p[name][active]>=0).all()
                    assert not np.any(curr&~minus&old)
                    if m in ('single','singlebias'):assert np.array_equal(p[name+'_minus'],p[f'{k}_fixed_minus'])
                    metrics=dict(incoming=(curr,new),prev=(curr,old),prev_held=(minus,old),incident_loss=(minus&~curr,old),prev_before=(before,old),prev_lost=(before&~curr,old),prev_rec=(~before&curr,old),now=(curr,active))
                    row={}
                    for field,(num,mask) in metrics.items():
                        dct[field]+=(num&mask)/mask.sum();den[field]+=mask/mask.sum()
                        row[field]=num[mask].mean()*100
                    steps.append(dict(**base,method=m,k=k,enter=labels[ids[k-1]],**row))
                totals.append(dict(**base,method=m,**{k:100*v.sum()/den[k].sum() for k,v in dct.items()}))
                acc[alpha,m].append((dct,den))
        for alpha in (1.,.1):
            for m in allmethods:
                ds=acc[alpha,m]
                for ref in ['fixed','online']:
                    if ref==m:continue
                    for field in ['acc','old24','later','displaced','incoming','incident_loss','prev','now','first','seen']:
                        d=np.stack([a[field].astype(float)-c[field] for (a,_),(c,_) in zip(ds,acc[alpha,ref])])
                        denom=np.stack([den[field] for _,den in ds])
                        sums=np.bincount(groups,weights=d.mean(0));counts=np.bincount(groups,weights=denom.mean(0))
                        ci=np.percentile(100*(draws@sums)/(draws@counts),[2.5,97.5])
                        per=100*d.sum(1)/denom.sum(1);s=per.reshape(5,5)
                        pair.append(dict(model=b,alpha=alpha,method=m,reference=ref,field=field,delta=per.mean(),lo=ci[0],hi=ci[1],seed_min=s.mean(1).min(),seed_max=s.mean(1).max(),order_min=s.mean(0).min(),order_max=s.mean(0).max(),positive_runs=(per>1e-9).sum()))
                if m in ['fixed','online','replay','extra','class','stack','admit']:
                    for j in range(24):
                        vals=[a['acc'][gold==j].mean()*100 for a,_ in ds]
                        taskrows.append(dict(model=b,alpha=alpha,method=m,intent=labels[j],acc=np.mean(vals)))
    write('by_step',steps);write('by_run',totals);write('paired',pair);write('per_intent',taskrows)
    summary=[]
    for b in ['t5','mini']:
        for alpha in [1.,.1]:
            for m in allmethods:
                rows=[r for r in totals if r['model']==b and r['alpha']==alpha and r['method']==m]
                assert len(rows)==25
                summary.append(dict(model=b,alpha=alpha,method=m,**{k:np.mean([r[k] for r in rows]) for k in rows[0] if k not in ('model','alpha','seed','order','method')}))
    write('summary',summary)
    for row in summary:
        print(row['model'],row['alpha'],row['method'],*[round(row[k],3) for k in ['acc','old24','later','displaced','prev','incoming','incident_loss','now']])
if __name__=='__main__':collect()
