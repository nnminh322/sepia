"""Independent checks, paired losses and uncertainty conditional on the fixed pilot banks."""
from features import *
from collections import Counter,defaultdict

def probes():
    index=read(H/'index.csv')
    assert len(index)==9840
    for view in ['full','body','clean']:
        a={q['code'] for q in index if q['split']=='train' and q['view']==view}
        b={q['code'] for q in index if q['split']=='test' and q['view']==view}
        assert len(a)==1920 and len(b)==719 and not a&b
    detail=read(H/'detail.csv')
    found=defaultdict(list)
    for r in detail:
        assert (r['prediction']==r['gold'])==bool(int(r['correct']))
        assert (r['expert']!=r['task'])==bool(int(r['miss']))
        assert int(r['correct'])==int(r['oracle'])-int(r['lost'])+int(r['fixed'])
        if r['expert']==r['task']:assert r['oracle']==r['correct']
        k=tuple(r[q] for q in ['encoder','router','fit','view'])
        found[k].append(r)
    for r in read(H/'summary.csv'):
        k=tuple(r[q] for q in ['encoder','router','fit','view'])
        vals=[x for x in found[k] if r['group'] in ('all',x['task']) or (r['group']=='pairs' and x['task'] in OTHER)]
        assert len(vals)==int(r['n'])
        for q in ('miss','lost','fixed','correct','oracle','paired_target'):assert int(r[q])==sum(int(x[q]) for x in vals)
        if r['group'] in ['pairs','all']:assert int(r['oracle'])==(247 if r['group']=='pairs' else 605)
    pairs=[]
    for (enc,method,fit,view),rows in found.items():
        if fit=='full' and view in ('A','B','shared','swap','body'):
            base={(r['task'],r['index']):r for r in found[enc,method,fit,'full']}
            data=[]
            for r in rows:
                if r['task'] not in OTHER:continue
                b=base[r['task'],r['index']]
                data.append([r['expert']!=b['expert'],int(b['correct'])>int(r['correct']),int(b['correct'])<int(r['correct']),
                             int(r['paired_target']),int(r['miss']),r['prediction']!=b['prediction']])
            assert len(data)==288
            pairs.append(dict(encoder=enc,router=method,view=view,n=len(data),
              **dict(zip(('switch','lost','fixed','other_in_pair','miss','answer_change'),np.sum(data,axis=0)))))
    save(H/'paired.csv',pairs)
    print('Pilot rows',len(detail),'verified')

def dual():
    records=read(H/'contract_detail.csv')
    obs=defaultdict(dict)
    for r in records:
        k=(r['task'],int(r['index']),r['intent'],r['template'])
        assert int(r['em'])==int(r['gold']==r['prediction'])
        assert int(r['valid'])==int(r['prediction'] in (('good','bad') if k[2]=='two' else d.FIVE.split(', ')))
        assert int(r['compatible'])==int(r['expert'] in (('imdb','sst2') if k[2]=='two' else ('amazon','yelp')))
        obs[r['method']][k]=r
    assert len(obs)==13 and all(len(v)==384 for v in obs.values())
    for r in read(H/'contract_summary.csv'):
        vals=[v for k,v in obs[r['method']].items() if r['group'] in ('all',k[0],k[2],k[3])]
        assert len(vals)==int(r['n'])
        for col in ('valid','compatible','em'):assert int(r[col])==sum(int(x[col]) for x in vals)
    rng=np.random.default_rng(251226)
    group=defaultdict(set)
    for t,i,k,v in obs['earliest']:group[t].add(i)
    assert sum(map(len,group.values()))==96
    # Resample reviews, retaining all four views. Keep both domains equally weighted.
    weights=np.hstack([rng.multinomial(len(g),np.ones(len(g))/len(g),size=20000) for g in group.values()])/96
    results=[]
    for method,vals in obs.items():
        for ref in ['earliest','t5_sig','t5_maha1',method.removesuffix('_filter')]:
            if method==ref or any(r['method']==method and r['reference']==ref for r in results):continue
            changes=[]
            for t,ids in group.items():
                for i in sorted(ids):
                    changes.append(np.mean([int(vals[t,i,k,v]['em'])-int(obs[ref][t,i,k,v]['em']) for k in ('two','five') for v in ('A','B')])*100)
            b=weights@np.array(changes)
            lo,hi=np.quantile(b,[.025,.975])
            results.append(dict(method=method,reference=ref,delta=np.mean(changes),lo=lo,hi=hi,n_reviews=len(changes)))
    save(H/'contract_effects.csv',results)
    print('Contract predictions',len(records),'verified')
if __name__=='__main__':
    probes();dual()
