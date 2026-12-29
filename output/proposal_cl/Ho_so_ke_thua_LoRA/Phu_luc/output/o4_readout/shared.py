"""Paths and checks for the frozen O4 comparison."""
from pathlib import Path
import sys,hashlib,json,csv,os
import numpy as np
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'o4_direct'
sys.path.insert(0,str(OLD))
import verify as v

def load(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def write(p,d):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False))
    q.replace(p)
def save(name,rows):
    p=OUT/name
    with p.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def order_labels(t):return list(dict.fromkeys(r['gold'] for r in v.D['tasks'][t]['rows'][:128]))
def views(d,t):
    m=d['sources'][t]
    return dict(old7=m['old7'],old43=m['old43'],base='base',greedy7=m['greedy7']) if t!='mnli' else {'base':'base'}
def lock():
    tasks=v.audit()
    ref=load(OLD/'sensitivity/design.json')
    assert ref['design']==v.TAG
    d=dict(primary=v.TAG,replicate=digest(OLD/'sensitivity/design.json'),protocol=digest(OUT/'protocol.md'),
           seeds=v.SEEDS,grid=[None,1.,.1,.01,.001,.0001,.00001],folds=3,sources={},levels={})
    for t,(cal,pred,greedy) in tasks.items():
        m={}
        if cal:
            selected=min(cal,key=lambda s:(-sum(int(r['forced_em']) for r in cal[s]),sum(float(r['nll']) for r in cal[s]),v.ORDER.index(s)))
            assert selected==ref['sources'][t]['forced_task'] and v.ORDER.index(selected)<v.ORDER.index(t)
            m.update(old7=selected,old43=selected+'_s43',greedy7=greedy)
        d['sources'][t]=m
        files={}
        for src in set(views(d,t).values())|set(v.STUDENTS):
            folder='sensitivity' if src.endswith('_s43') else 'predictions'
            path=OLD/f'{folder}/{t}__{src}.csv'
            if folder=='sensitivity':
                a=ref['sources'][t]
                h=a.get('forced_hashes',a['hashes'])
                v.check_pred(t,src,folder,sha(json.dumps(h,sort_keys=True)),d['replicate'])
            files[src]=digest(path)
        d['levels'][t]=dict(sorted(files.items()))
    return d
def refrows(d,t,src):
    folder='sensitivity' if src.endswith('_s43') else 'predictions'
    path=OLD/f'{folder}/{t}__{src}.csv'
    assert digest(path)==d['levels'][t][src]
    rows={int(z['index']):z for z in v.csvrows(path)}
    return [rows[z['index']] for z in v.D['tasks'][t]['rows'][128:]]
def keypath(t,src):return OUT/'features'/f'{t}__{src}.npz'
