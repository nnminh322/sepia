"""Re-score every held-out decision independently of model caches."""
import csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def rows(file):
    with (H/(file+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def close(x,y):
    assert np.isclose(float(x),float(y),atol=1e-7),(x,y)
def cmp(r,key,arr):
    close(r[key],100*np.mean(arr))
def check_pair(a,b):
    assert a['index']==b['index'] and a['frame']==b['frame'] and a['split']==b['split']
    assert a['task']=='0' and b['task']=='1'
def main():
    templates=[];seen=set()
    for file,splits,n in [('queries',['new'],96),('stress_queries',['scope'],36),('coverage_queries',['must'],36),('factors_queries',['must'],36)]:
        s={r['hash'] for r in rows(file) if r['split'] in splits}
        assert len(s)==n and seen.isdisjoint(s)
        seen.update(s)
    assert len(seen)==204
    for file,name in [('queries','choices'),('stress_queries','stress_choices')]:
        a=rows(file);b=rows(name)
        for i in range(0,len(b),2):
            check_pair(*b[i:i+2])
            assert a[int(b[i]['query'])]['hash']==a[int(b[i+1]['query'])]['hash']
        for b0 in b:
            assert all(b0[k]==a[int(b0['query'])][k] for k in ('index','frame','split','task'))
        if name=='choices':
            tables=rows('summary')+rows('frames')
            ep={(q['index'],s):q['pred'] for q in rows('mnli') for s in [int(q['seed'])]}
            labels=['entailment','contradiction']
        else:tables=rows('stress_scores')
        for r in tables:
            method=r['method'];pick=[i for i in b if i['split']==r['split'] and r['frame'] in ['-1',i['frame']]]
            col='task' if method=='correct_route' else method
            assert len(pick)==int(r['n']) and all(i[col] in ('0','1') for i in pick)
            hit=np.array([i['task']==i[col] for i in pick]).reshape(-1,2)
            cmp(r,'route',hit);cmp(r,'pair',hit.all(1))
            if name=='choices':
                pred=np.array([[(ep[(i['index'],s)]==labels[int(i[col])])==
                    (a[int(i['query'])]['gold']==labels[int(i['task'])]) for s in (7,27,47)] for i in pick])
                cmp(r,'em',pred);cmp(r,'both_em',pred.reshape(-1,2,3).all(1))
    for r in rows('coverage_scores'):
        test=[i for i in rows('coverage_choices') if i['train']==r['train'] and i['split']!='free']
        hit=np.array([i['task']==i[r['method']] for i in test]).reshape(-1,2,2)
        cmp(r,'must',hit[:,0]);cmp(r,'impossible',hit[:,1]);cmp(r,'all_four',hit.all((1,2)))
        cmp(r,'balanced',hit)
    decisions=rows('factor_choices')
    for r in rows('factor_scores'):
        method=r['method'];target={'mode':'modality','sign':'polarity'}.get(method,'gold')
        block=[i for i in decisions if i['protocol']==r['protocol'] and i['view']==r['view'] and r['frame'] in ['-1',i['frame']]]
        assert len(block)==int(r['n'])
        hit=np.array([i[method]==i[target] for i in block]).reshape(-1,4)
        cmp(r,'acc',hit);cmp(r,'groups',hit.all(1))
    print('Verified MNLI scores, paired decisions, disjoint test bodies and all factor probes')
    if not (H/'field_scores.csv').exists():return
    x=rows('field_queries');q=rows('field_choices')
    models=('boolq','multirc')
    idx={(r['task'],r['index'],r['prompt'],r['expert']):r for r in rows('field_decode')}
    assert len(idx)==1280 and len(q)==640
    for r in rows('field_scores'):
        route=[];em=[]
        for z in q:
            b=x[int(z['query'])];group=r['group'];t=int(b['task'])
            if b['split']=='native_test' and group!='native':continue
            if b['split']=='test' and group not in ('combined','proposed'+b['proposed'],'frame'+b['frame']):continue
            name=r['method'];m=int(z[name]) if name in z else {'assigned':t,'other':1-t,'only_boolq':0,'only_multirc':1}[name]
            route.append(t==m)
            v=idx[models[t],b['index'],b['slot'],models[m]]
            assert v['gold']==b['gold'].lower()
            em.append(v['prediction']==v['gold'])
        cmp(r,'em',em);cmp(r,'route',route)
        if group!='native':
            cmp(r,'both_em',np.array(em).reshape(-1,2).all(1))
            cmp(r,'both_routes',np.array(route).reshape(-1,2).all(1))
    if (H/'cross.csv').exists():
        cs=rows('cross')
        assert len(cs)==512
        for m in ('rule','train','aux'):
            assert all(v[m]==v['task']==x[int(v['query'])]['task'] for v in cs)
        assert sum(z['original_sig']=='0' for z in q if x[int(z['query'])]['split']=='test')==512
    print('Verified 1,280 O4 expert generations against all field scores')
if __name__=='__main__':main()
