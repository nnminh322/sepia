"""Resplit the same 60 training examples; no extra inference or new examples."""
from audit import read, check_or_write
from collections import defaultdict
from statistics import mean
import random

def main():
    rows=read('support')
    out=[]
    for t in read('teachers'):
        if int(t['unique'])<2:continue
        task=t['task']
        by=defaultdict(dict)
        selected={}
        for r in rows:
            if r['task']==task and r['teacher']!='base':
                by[r['index']][r['teacher']]=float(r['kappa'])
                selected[r['index']]=r['selected']
        assert len(by)==60
        pool=list(next(iter(by.values())))
        rng=random.Random(202612+int(t['stage']))
        keys=sorted(by,key=int)
        deltas=[]
        for _ in range(1000):
            shuffled=rng.sample(keys,len(keys))
            cal=shuffled[:12]
            chosen=max(pool,key=lambda u:sum(by[i][u] for i in cal))
            deltas.append(sum(by[i][chosen]-by[i][selected[i]] for i in shuffled[12:])/48)
        d=dict(task=task,repeat=len(deltas),positive=sum(v>0 for v in deltas),
               mean_difference=round(mean(deltas),7),p05=round(sorted(deltas)[49],7),
               p95=round(sorted(deltas)[949],7))
        print(d)
        out.append(d)
    check_or_write('stability',out)
if __name__=='__main__':main()
