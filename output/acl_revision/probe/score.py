"""Use the original prompt and bank for each expert, independently of the router's view."""
from features import *
from collections import defaultdict
def key(r):return r['task'],int(r['index']),r['expert']
def cached():
    return {key(r):r for r in d.read('answers.csv') if r['prompt']=='original'}
def missing():
    from decode import main
    from src.sigroute.evaluation.metrics_text import normalize_answer
    gold={(t,i):normalize_answer(y) for t,i,k,y,p in d.instances() if k=='original'}
    obs=cached()
    assert all(r['gold']==gold[t,i] for (t,i,e),r in obs.items())
    requests=defaultdict(set)
    for r in read(H/'routes.csv'):
        t,i,e=key(r)
        if (t,i,e) not in obs:requests[e].add((t,i,'original'))
    # Repeat one known prediction for every adapter used in the second pass.
    for e in ORDER:
        t,i,_=next(x for x in obs if x[2]==x[0]==e)
        requests[e].add((t,i,'original'))
    main(requests,dest=str(H/'more.csv'))
    print('EXTRA DONE',flush=True)

def report():
    runs=read(H/'routes.csv')
    obs=cached()
    checks=0
    for r in read(H/'more.csv'):
        assert r['prompt']=='original' and int(r['em'])==int(r['gold']==r['prediction'])
        if key(r) in obs:
            assert obs[key(r)]==r
            checks+=1
        obs[key(r)]=r
    assert checks==15
    detail=[]; groups=defaultdict(list)
    for r in runs:
        t,i,e=key(r)
        val=obs[t,i,e];base=obs[t,i,t]
        assert base['gold']==val['gold']
        a,b=int(base['em']),int(val['em'])
        o=dict(**r,miss=int(e!=t),paired_target=int(e==OTHER.get(t)),gold=val['gold'],prediction=val['prediction'],
               correct=b,oracle=a,lost=int(b<a),fixed=int(b>a))
        detail.append(o)
        for group in (['all'] if r['view'] in ['full','body','clean'] else [])+(['pairs'] if t in OTHER else [])+[t]:
            groups[group,r['encoder'],r['router'],r['fit'],r['view']].append(o)
    save(H/'detail.csv',detail)
    results=[]
    for (group,enc,name,fit,view),records in groups.items():
        n=len(records)
        assert len({(r['task'],r['index']) for r in records})==n
        assert n=={'all':720,'pairs':288}.get(group,48)
        obj={m:sum(r[m] for r in records) for m in ('miss','paired_target','oracle','correct','lost','fixed')}
        assert obj['oracle']-obj['correct']==obj['lost']-obj['fixed']
        results.append(dict(group=group,encoder=enc,router=name,fit=fit,view=view,n=n,**obj,
                       id_acc=100*(1-obj['miss']/n),em=100*obj['correct']/n))
    save(H/'summary.csv',results)
    print('verified',len(detail),'rows, fresh',len(read(H/'more.csv'))-checks,'repeats',checks)
    for r in results:
        if r['group']=='all':print(*[r[k] for k in ('encoder','router','fit','view','miss','correct','lost','fixed')])
if __name__=='__main__':
    if '--report' not in sys.argv:missing()
    report()
