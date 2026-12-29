"""Post-hoc policy illustration, using validation scores only for the assignment.
This is sensitivity analysis. All pilots are exploratory on the same two tasks.
"""
from pathlib import Path
import csv
from collections import Counter
import statistics as st

HERE=Path(__file__).resolve().parent
# Persisted floats for rank 2, 16,384 features, five classes. No router in this probe.
COST={'old':0, 'recombine':4, 'free_output':10, 'free_input':32768, 'free_both':32778}
TOLERANCE=(0.,1.,2.)


def main():
    data={}
    with (HERE/'anchored.csv').open() as f:
        for r in csv.DictReader(f):
            if r['bank']!='learned':
                continue
            key=r['target'],int(r['seed']),int(r['n'])
            data.setdefault(key,{})[r['split'],r['method']]=float(r['accuracy'])
    rows=[]
    for (target,seed,n),d in data.items():
        top=max(d['val',m] for m in COST)
        for delta in TOLERANCE:
            best=min((m for m in COST if top-d['val',m]<=delta+1.e-8),key=COST.get)
            rows.append(dict(target=target,seed=seed,n=n,tolerance_pp=delta,
                             selected=best,added_floats=COST[best],val_top=top,
                             val_score=d['val',best],test_selected=d['test',best],
                             test_full=d['test','free_both'],test_old=d['test','old']))
    with (HERE/'selection.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for delta in TOLERANCE:
        for n in sorted(set(r['n'] for r in rows)):
            rr=[r for r in rows if r['tolerance_pp']==delta and r['n']==n]
            print(delta,n,dict(Counter(r['selected'] for r in rr)),
                  'mean chosen/full/old, stored %',
                  *[round(st.mean(r[k] for r in rr),2) for k in ['test_selected','test_full','test_old']],
                  round(100*st.mean(r['added_floats'] for r in rr)/COST['free_both'],2))

if __name__=='__main__':
    main()
