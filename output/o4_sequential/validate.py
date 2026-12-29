"""Independently aggregate saved strings and check matched comparisons and CIs."""
import csv
import itertools
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent

def read(path):
    with (HERE/path).open(newline='') as f:
        return list(csv.DictReader(f))

def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-9),(a,b)

def main():
    with (HERE/'design.json').open() as f:
        spec=json.load(f)
    order=spec['order']
    seeds=[str(s) for s in spec['seeds']]
    cases=read('predictions.csv')
    assert len(cases)==len(set((r['seed'],r['task'],r['group']) for r in cases))==7629
    cols=list(cases[0])[5:]
    assert len(cols)==17
    groups=defaultdict(list)
    seen=defaultdict(set)
    for r in cases:
        groups[r['seed'],r['task']].append(r)
        seen[r['task'],r['group']].add((r['index'],r['gold']))
    assert len(seen)==2543 and all(len(s)==1 for s in seen.values())
    macro=read('macro.csv')
    summary=read('by_task.csv')
    valid=read('by_seed.csv')
    assert len(summary)==15 and len(valid)==45 and len(macro)==8
    sizes=Counter(r['task'] for r in cases)
    assert sum(sizes[t]//3 for t in order[1:])==2351
    means={}
    for row in valid:
        t,s=row['task'],row['seed']
        grp=groups[s,t]
        assert len(grp)==int(row['n'])==sizes[t]//3
        for m in cols:
            a=100*sum(r[m]==r['gold'] for r in grp)/len(grp)
            close(a,row[m])
            means[t,s,m]=a
    def avg(ts,ss,m):
        return sum(means[t,s,m] for t,s in itertools.product(ts,ss))/(len(ts)*len(ss))
    for row in summary:
        for m in cols:
            close(avg([row['task']],seeds,m),row[m])
    for row in macro:
        for m in cols:
            close(avg(order if row['scope']=='all' else order[1:],seeds if row['seed']=='mean' else [row['seed']],m),row[m])
    splits={r['group']:r['tasks'].split() for r in read('exploratory.csv')}
    assert sorted(sum(splits.values(),[]))==sorted(order[1:])
    changes=read('contrasts.csv')
    for r in changes:
        ts={'after_mnli':order[1:],'all':order,**splits}.get(r['scope'],[r['scope']])
        close(avg(ts,seeds,r['method'])-avg(ts,seeds,r['reference']),r['delta'])
        assert -100<=float(r['lo'])<=float(r['hi'])<=100
        assert sum(int(r[k]) for k in ('wins','ties','losses'))==len(ts)
    cells=read('matrix.csv')
    stages=read('stages.csv')
    assert len(cells)==360 and len(stages)==45
    for r in cells:
        for m in ['residual','linear','scores','fixed']:
            close(100*int(r[m])/int(r['n']),means[r['task'],r['seed'],m])
    for r in stages:
        for m in ['residual','linear','scores','fixed']:
            close(avg(order[:int(r['stage'])],[r['seed']],m),r[m])
    print('Independent aggregation passed for',len(cols),'columns,',len(cases),'rows and',len(cells),'matrix cells.')

if __name__=='__main__':
    main()
