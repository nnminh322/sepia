"""Summarize paired outcomes. Bootstrap resamples held-out input groups, not seeds."""
from pathlib import Path
import csv,json,math,hashlib,argparse
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
TASKS=['rte','amazon','multirc']
AB=list('ABCDEFG')
PRESPEC=[('F','B'),('F','C'),('F','G'),('F','E'),('B','A'),('F','A'),('F','D'),('E','B'),('E','C'),('C','B'),('D','B'),('G','B')]
def read(p):
    with (HERE/p).open(newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
    with (HERE/p).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def obj(p):return json.loads((HERE/p).read_text())
def r(x):return round(float(x),6)
def audit(t,arms,seed):
    o=obj(t+'.json')
    a=o['rows']
    assert len(a)==320==len({v['group'] for v in a})==len({v['index'] for v in a})
    assert len({v['prompt_hash'] for v in a})==320
    earlier={int(z['index']) for z in read('../gap_audit/support.csv') if z['task']==t}
    assert not earlier.intersection({v['index'] for v in a})
    k=obj(t+'_kd.json')
    seq=k['assignments']
    assert len(seq)==128 and [v['index'] for v in seq]==[v['index'] for v in a[:128]]
    assert Counter(v['F'] for v in seq)==Counter(v['G'] for v in seq)
    assert set(o['cal'])<=set(i for i,v in enumerate(seq) if v['F']) and len(o['cal'])==12
    for teacher in o['options']:
        assert math.isclose(k['cal'][teacher],np.mean([seq[i]['kappa'][teacher] for i in o['cal']]),rel_tol=1e-6)
    assert k['teacher']==max(k['cal'],key=k['cal'].get)
    for i,v in enumerate(seq):
        for m in 'CDEFG':
            assert bool(v[m])==bool(v['F'])
            expected=.5*a[i]['prox']*v['kappa'][v[m]]*k['scale'][m] if v[m] else 0.
            assert math.isclose(v['coef'][m],expected,rel_tol=2e-6)
        if v['F']:
            assert v['C']=='base' and v['E']==k['teacher']
            assert all(v[key] in o['options'] for key in 'DEFG')
    assert all(math.isclose(sum(v['coef'][m] for v in seq),128*k['raw_mean']['F'],rel_tol=1e-7) for m in 'CDEFG')
    ref=None
    records=[]
    for m in arms:
        log=obj(f'{t}-{seed}-{m}.json')
        assert log['arm']==m and log['task']==t and log['seed']==seed
        steps=log['steps']
        assert len(steps)==32 and log['batch']==8
        order=[s['idx'] for s in steps]
        if ref is None:ref=order
        assert ref==order
        assert all(sorted(sum(order[j:j+16],[]))==list(range(128)) for j in [0,16])
        assert all(math.isfinite(s['loss']) and math.isfinite(s['norm']) for s in steps)
        if m in ['A','B']: assert all(s['kd']==0 for s in steps)
        else:assert any(s['kd']>0 for s in steps)
        iskd=m not in ['A','B']
        coeff=[(v['coef'][m] if m!='C0' else v['coef']['C']/k['scale']['C']) if iskd else 0 for v in seq]
        d=dict(task=t,arm=m,train=128,through_gate=sum(bool(v['F']) for v in seq) if iskd else 0,
               mean_coefficient=r(np.mean(coeff)),max_coefficient=r(max(coeff)),scale=r(k['scale'].get(m,1 if m=='C0' else 0)),
               mean_KL_term=r(np.mean([s['kd'] for s in steps])),mean_supervised_term=r(np.mean([s['ce'] for s in steps])),
               steps_clipped=sum(s['norm']>1 for s in steps),seconds=r(log['seconds']),ckpt=log['sha256'])
        records.append(d)
    return records
def arrays(t,m,seed):
    name=f'{t}-{seed}-{m}'
    meta=obj(t+'.json')['rows']
    hold=sorted(meta[128:],key=lambda q:q['index'])
    data=read(name+'.csv')
    assert len(data)==192
    vocab={q['gold'].lower() for q in meta[:128]}
    digest=obj(name+'.json')['sha256']
    for z,j in zip(data,hold):
        assert (z['task'],z['arm'],int(z['seed']))==(t,m,seed) and z['sha256']==digest
        assert j['index']==int(z['index']) and j['gold']==z['gold'] and j['group']==z['group']
        assert (z['pred']==z['gold'].lower())==bool(int(z['em']))
        assert (z['pred'] not in vocab)==bool(int(z['invalid']))
        assert (z['forced']==z['gold'])==bool(int(z['forced_em']))
        assert abs(float(z['nll'])*len(j['y'])+float(z['gold_logp']))<1e-4
    return {k:np.array([float(z[k]) for z in data]) for k in ['em','invalid','unfinished','forced_em','nll','truncated']}
def aggregate(t,arm,d):
    return dict(task=t,arm=arm,n=len(d['em']),correct=int(sum(d['em'])),em_pct=r(d['em'].mean()*100),
                nll=r(d['nll'].mean()),invalid=int(d['invalid'].sum()),unfinished=int(d['unfinished'].sum()),
                forced_pct=r(d['forced_em'].mean()*100))
def contrast(t,first,second,d1,d2,indices):
    change=d1['em']-d2['em']
    dnll=d1['nll']-d2['nll']
    def ci(d,scale):
        samples=np.mean(d[indices],axis=1)*scale
        return [r(v) for v in np.quantile(samples,[.025,.975])]
    lo,hi=ci(change,100)
    nl,nh=ci(dnll,1)
    return dict(task=t,contrast=first+'-'+second,n=len(change),wins=int((change==1).sum()),losses=int((change==-1).sum()),
                delta_pp=r(change.mean()*100),low=lo,high=hi,delta_nll=r(dnll.mean()),nll_low=nl,nll_high=nh,
                forced_delta_pp=r((d1['forced_em']-d2['forced_em']).mean()*100))
def main(seed,extra):
    arms=AB+(['C0'] if extra else [])
    pairs=PRESPEC+([('C0','B'),('C','C0'),('F','C0'),('E','C0')] if extra else [])
    logs=[v for t in TASKS for v in audit(t,arms,seed)]
    dump('train_summary.csv',logs)
    by={t:{m:arrays(t,m,seed) for m in arms} for t in TASKS}
    by['macro']={m:{k:np.concatenate([by[t][m][k] for t in TASKS]) for k in by[TASKS[0]][m]} for m in arms}
    rng=np.random.default_rng(73954)
    matrices={t:rng.integers(192,size=(10000,192),dtype=np.int32) for t in TASKS}
    matrices['macro']=np.column_stack([matrices[t]+i*192 for i,t in enumerate(TASKS)])
    for tag,keep in [('multirc_whole',0),('multirc_truncated',1)]:
        ok=by['multirc']['A']['truncated']==keep
        by[tag]={m:{k:a[ok] for k,a in d.items()} for m,d in by['multirc'].items()}
        matrices[tag]=rng.integers(ok.sum(),size=(10000,int(ok.sum())),dtype=np.int32)
    scores=[]; comparisons=[]
    for t,groups in by.items():
        scores.extend(aggregate(t,m,groups[m]) for m in arms)
        comparisons.extend(contrast(t,a,b,groups[a],groups[b],matrices[t]) for a,b in pairs)
    dump('scores.csv',scores)
    dump('contrasts.csv',comparisons)
    for line in scores:
        if line['task']=='macro':print(line)
    print('Verified all records.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=7)
    ap.add_argument('--main-only',action='store_true')
    args=ap.parse_args()
    main(args.seed,not args.main_only)
