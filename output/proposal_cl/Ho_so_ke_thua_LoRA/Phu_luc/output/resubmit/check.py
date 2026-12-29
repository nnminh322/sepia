"""Verify the published-in-this-directory aggregates. No torch or old files needed."""
from pathlib import Path
import csv
from collections import Counter

HERE=Path(__file__).resolve().parent
def table(name):
    with (HERE/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def group(rows,**terms):
    return [r for r in rows if all(r[k]==str(v) for k,v in terms.items())]
def count(rows,key):
    return sum(int(r[key]) for r in rows)

def check():
    inp=table('inputs')
    assert len(inp)==15 and count(inp,'n')==55650
    rows=sum([table('fold'+str(f)) for f in range(3)],[])
    assert len(rows)==360
    comp=table('comparison')
    assert len(comp)==8 and {r['method'] for r in comp}=={r['method'] for r in rows}
    out={}
    for item in comp:
        method=item['method']
        sub=group(rows,method=method)
        assert len(sub)==45
        rates=[]
        for t in inp:
            per=group(sub,task=t['task'])
            assert sorted(r['fold'] for r in per)==list('012')
            assert count(per,'n')==int(t['n'])
            rates.append(count(per,'errors')/int(t['n']))
        for k in ('errors','n','fixed','broken','changed'):
            assert count(sub,k)==int(item[k])
        assert abs(sum(rates)*100/15-float(item['macro_error_pct']))<.0000051
        out[method]=count(sub,'errors')
    assert out=={'L2':1478,'L2_K5':238,'shared_K5':6,'t_K5':238,'submitted_K5_r8':210,
                 'Gaussian_K5':231,'Gaussian_K5_r8':216,'t_K10':203}
    for r in rows:
        ref=group(rows,fold=r['fold'],task=r['task'],method='submitted_K5_r8')[0]
        assert int(ref['errors'])+int(r['broken'])-int(r['fixed'])==int(r['errors'])
        assert int(r['broken'])+int(r['fixed'])<=int(r['changed'])
    print('Task ID errors',out)
    m=table('metric')
    p=table('prefix')
    assert len(m)==360 and len(p)==84
    for k,total in [(1,6),(5,6)]:
        assert count(group(m,scatter_K=k,centers=k,shape='full'),'errors')==total
    for row in group(m,shape='full',scatter_K=5,centers=5):
        base=group(rows,method='shared_K5',task=row['task'],fold=row['fold'])[0]
        assert row['errors']==base['errors'] and row['n']==base['n']
    for order in [3,4]:
        for f in range(3):
            path=group(p,order=order,fold=f)
            assert [int(v['stage']) for v in path]==list(range(2,16))
            assert int(path[-1]['errors'])==count(group(rows,method='shared_K5',fold=f),'errors')
            assert all(int(v['old_to_old'])+int(v['old_to_new'])==int(v['changed']) for v in path)
    print('Shared covariance checked by two whitening implementations and two causal orders.')
    stages=table('stages')
    assert len(stages)==364
    for run in set(r['run'] for r in stages):
        assert Counter(int(r['stage']) for r in group(stages,run=run))=={i:i-1 for i in range(2,15)}
    cols=['n','changed','lost','gained','lost_outside','lost_outside_in_added']
    for tag,expected in [('1',[109988,38,17,13,0,0]),('0',[1498836,303,148,0,147,147])]:
        sub=group(stages,same_schema=tag)
        assert [count(sub,c) for c in cols]==expected
        print('Same train label set?',tag,dict(zip(cols,expected)))
    amazon=table('amazon')
    for seed,loss,recover in [(7,9,9),(43,11,10)]:
        a=group(amazon,seed=seed,stage=10,task='imdb')
        assert len(a)==13 and count(a,'lost')==loss and count(a,'gained')==0
        assert all(r['after'] not in ('good','bad') for r in a)
        assert sum(r['binary_diagnostic']==r['gold'] for r in group(a,lost=1))==recover
        y=group(amazon,seed=seed,stage=10,task='yelp')
        assert count(y,'gained')-count(y,'lost')=={7:1,43:4}[seed]
    # Appendix Tables 7, 9. All non-MultiRC rank-8 errors fall on 7600-row tasks.
    for order,excluded in [(3,0),(4,4)]:
        bound=((189-65-excluded)/7600+65/4848)*100/14
        print('Conditional FT bound O%d %.6f'%(order,bound))
    print('All checks passed.')
if __name__=='__main__':
    check()
