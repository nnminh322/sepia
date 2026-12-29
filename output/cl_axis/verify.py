"""Audit policy EM from saved tables, without MLX or original feature caches."""
from pathlib import Path
import csv
from statistics import mean
from math import isclose
root=Path(__file__).resolve().parent
def load(f):
    with (root/f).open(newline="") as fh:return list(csv.DictReader(fh))
def by_pair(f):
    return {(r['task'],r['seed']):r for r in load(f)}
def check():
    old=by_pair('../o4_sequential/by_seed.csv')
    enc=by_pair('encoder.csv')
    support=by_pair('support.csv')
    choice=by_pair('control_selection.csv')
    assert len(choice)==42 and choice.keys()==support.keys()==enc.keys()
    out=[]
    for k,d in choice.items():
        u=old[k]
        b=float(d['decoder_loss'])
        m=float(d['mnli_loss'])
        e=float(enc[k]['linear_cv'])
        assert e==float(d['encoder_loss']) and isclose(b-m,float(support[k]['linear_cv']),abs_tol=1e-12)
        losses={'decoder':b,'encoder':e,'mnli':m}
        assert d['without']==min(['decoder','encoder'],key=losses.get)
        assert d['plus']==min(losses,key=losses.get)
        assert d['two']==min(['decoder','mnli'],key=losses.get)
        a=dict(decoder=float(u['base_linear']),encoder=float(enc[k]['em']),mnli=float(u['linear']),fresh=float(u['lora']))
        a.update(cv=a[d['two']],base_cv=a[d['without']],plus_cv=a[d['plus']])
        a.update(oracle_base=max(a['decoder'],a['encoder']),oracle_two=max(a['decoder'],a['mnli']),
                 oracle_history=max(a['decoder'],a['encoder'],a['mnli']))
        out.append(dict(task=k[0],**a))
    for q in load('control.csv'):
        assert isclose(mean(r[q['method']] for r in out),float(q['em']),abs_tol=1e-8)
    for q in load('control_tasks.csv'):
        for name in ('decoder','encoder','mnli','fresh','cv','base_cv','plus_cv'):
            assert isclose(mean(r[name] for r in out if r['task']==q['task']),float(q[name]),abs_tol=1e-8)
    print('Verified',len(out),'task-seed decisions')
    for group,subset in [('all',out),('without four sentiment tasks',[r for r in out if r['task'] not in {'amazon','imdb','sst2','yelp'}])]:
        print(group,{m:round(mean(r[m] for r in subset),4) for m in out[0] if m!='task'})
    print('Oracle headroom from adding MNLI, per task')
    for t in dict.fromkeys(k[0] for k in choice):
        print(t,round(mean(r['oracle_history']-r['oracle_base'] for r in out if r['task']==t),4))
if __name__=='__main__':check()
