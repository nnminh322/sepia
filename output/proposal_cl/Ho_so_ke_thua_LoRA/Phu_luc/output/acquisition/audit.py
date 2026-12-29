"""Audit saved EM and compare decoder-only additions with the earlier single-source control."""
from pathlib import Path
from statistics import mean
from math import isclose
import csv
P=Path(__file__).resolve().parent
def read(filename):
    with (P/filename).open() as f:
        return list(csv.DictReader(f))
rows=read('results.csv')
assert len(rows)==len({(r['seed'],r['task'],r['head'],r['n']) for r in rows})==168
for r in rows:
    for key,opts in {'base':['D','E'],'src':['S_D','S_E'],'both':['D','E','S_D','S_E'],'with_source_D':['D','E','S_D']}.items():
        k=min(opts,key=lambda k:float(r[k+'_loss']))
        assert r[key+'_pick']==k and r[key]==r[k]
        if key in ('base','both'):
            assert float(r[key+'_oracle'])==max(float(r[v]) for v in opts)
prior={r['task']:r for r in read('../cl_axis/control_tasks.csv')}
senti={'amazon','yelp','sst2','imdb'}
matched=[]
for r in read('by_task.csv'):
    if r['head']!='softmax':continue
    t=r['task']
    g=[q for q in rows if q['head']=='softmax' and q['task']==t]
    assert len(g)==3 and all(q['source_id']==r['src'] for q in g)
    for k in ('base','both','source_only','S_D','S_E'):
        assert isclose(float(r[k]),mean(float(q[k if k!='source_only' else 'src']) for q in g))
    a=prior[t]
    b=float(a['base_cv'])
    assert isclose(b,float(r['base']))
    m=float(a['plus_cv'])
    d=mean(float(q['with_source_D']) for q in g)
    if r['src']=='mnli':assert isclose(m,d)
    matched.append(dict(task=t,source=r['src'],base=b,base_mnli_D=m,base_source_D=d,base_source_ED=float(r['both']),delta_vs_first_D=d-m,delta_vs_base_ED=float(r['both'])-b))
assert len(matched)==14
with (P/'matched.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=matched[0].keys())
    w.writeheader();w.writerows(matched)
for group,func in [('all',lambda t:True),('sentiment',lambda t:t in senti),('rest',lambda t:t not in senti)]:
    print(group,{k:round(mean(r[k] for r in matched if func(r['task'])),3) for k in list(matched[0])[2:]})
for r in matched:print(r['source'],r['task'],*[round(x,2) for x in list(r.values())[2:]])
