"""Verify saved artifacts with Python and NumPy, no raw text or GPU needed."""
from base import *
from itertools import groupby
def close(x,y):assert abs(float(x)-float(y))<1e-7,(x,y)
def main():
    assert read('trace_sources')==read('trace_locked')
    checked=0;transitions=0
    for d in datasets:
        rows=read(d+'_index')
        for k in ('text_hash','t5_hash','mini_hash'):
            assert not set(r[k] for r in rows if r['split']=='support')&set(r[k] for r in rows if r['split']=='eval')
        if d=='quail':assert not set(r['group'] for r in rows if r['split']=='support')&set(r['group'] for r in rows if r['split']=='eval')
        labels,y,tr,te=sets(d,rows,7)
        assert len(set(np.bincount(y[te])))==1
        ref=read(d+'_sig')
        assert [int(q['row']) for q in ref]==te.tolist() and [int(q['gold']) for q in ref]==y[te].tolist()
        ix=read(d+'_support')
        for sd in seeds:
            _,_,tr,_=sets(d,rows,sd)
            assert [int(r['row']) for r in ix if int(r['seed'])==sd]==tr.tolist()
        for b in ('t5','mini'):
            pred=read(f'{d}_{b}_pred');scores=read(f'{d}_{b}_scores')
            final={}
            for seed in seeds:
                a=[q for q in pred if int(q['seed'])==seed]
                assert [int(q['row']) for q in a]==te.tolist()
                assert [int(q['gold']) for q in a]==y[te].tolist()
                for q in scores:
                    if int(q['seed'])!=seed:continue
                    m=q['method'];p=np.array([int(r[m]) for r in a])
                    assert min(p)>=0 and max(p)<len(labels)
                    assert sum(p==y[te])==int(q['correct'])
                    close(q['acc'],np.mean(p==y[te])*100);checked+=1
                    final[seed,m]=p
            r=read(f'{d}_{b}_steps')
            with np.load(H/f'{d}_{b}_steps.npz') as aux:
                for q in r:
                    sd=int(q['seed']);v=q['feature']
                    key=f"{sd}_{q['order']}_{v}_{q['step']}"
                    ids=list(map(int,q['ids'].split()))
                    test=y[te];now=np.isin(test,ids)
                    p=aux[key]
                    assert (np.isin(p,ids)==now).all()
                    anchor=np.isin(test,ids[:len(labels)//3])
                    close(q['acc'],100*np.mean(p[now]==test[now]))
                    close(q['anchor'],100*np.mean(p[anchor]==test[anchor]))
                    if int(q['old']):
                        ok=prev==test
                        re=aux[key+'_metric_only']==test
                        held=aux[key+'_bank_only']==test
                        assert sum(ok&~held)==int(q['lost_frozen'])
                        assert sum(ok&~re)==int(q['lost_reorder'])
                        assert sum(ok&re&(p!=test))==int(q['lost_new'])
                        assert sum((prev>=0)&~ok&(p==test))==int(q['regained'])
                        transitions+=1
                    if len(ids)==len(labels):assert np.array_equal(p,final[sd,'maha_'+v+('24' if b=='t5' else '6')])
                    prev=p
        print(d,'eval',len(te),'IDs',len(labels))
    rows=read('sgd_index');lab,y,_,_=sets('sgd',rows,7)
    for b in ('mini','t5','reverse'):
        for kind in (['matched'] if b=='reverse' else ['matched','competition']):
            records=read(f'sgd_{b}_{kind}')
            for r in records:
                i=int(r['row']);t=int(r.get('gold',r.get('target')))
                p=int(r.get('prior',r.get('rival')))
                assert y[i]==t and rows[i]['prior']==lab[p] and p!=t
                other=int(r['random']) if kind=='competition' else next(k for k in [int(r['left']),int(r['right'])] if k!=p)
                assert int(r.get('actual',r.get('after_prior'))) in [p,int(r['before'])]
                assert int(r.get('control',r.get('after_random'))) in [other,int(r['before'])]
                assert int(r['before']) not in [p,other] and t!=other
            if kind=='matched':
                for q in read('matched'):
                    if q['encoder']!=b:continue
                    groups=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
                    for r in records:
                        if r['rule']==q['rule'] and r['view']==q['view']:
                            groups[r['target']][r['left'],r['right']][r['prior']].append((r['control']==r['target'])-(r['actual']==r['target']))
                    assert all(len(gg)==2 for g in groups.values() for gg in g.values())
                    val=np.mean([np.mean([np.mean([np.mean(a) for a in gg.values()]) for gg in g.values()]) for g in groups.values()])
                    close(100*val,q['gap'])
    print('Passed',checked,'seed metrics and',transitions,'stream transitions; matched-ID checks passed.')
if __name__=='__main__':main()
