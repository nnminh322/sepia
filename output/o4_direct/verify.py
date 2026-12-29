"""Check identities, prefix eligibility, student logs and alignment without reloading the model."""
from pathlib import Path
import json,csv,hashlib,string,math,os,sys
import numpy as np
H=Path(__file__).resolve().parent
BHASH='bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (H/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
def norm(s):return ' '.join(s.lower().translate(str.maketrans('','',string.punctuation)).split())
D=read(H/'design.json')
ORDER=D['order']
SEEDS=D['seeds']
STUDENTS=[f'new{s}' for s in SEEDS]
TAG=digest(H/'design.json')
def source_sha(t):return sha(json.dumps(D['old'][t],sort_keys=True))
def check_student(t,s):
    name=f'{s}-{t}'
    if name in D['reuse']:
        k=D['reuse'][name]
        log=read(H.parent/k['log'])
        path=H.parent/k['path']
        assert log['sha256']==k['sha256']
        if log['arm']=='B':assert log['task']==t
        else:assert log['arm']=='none' and t=='amazon'
    else:
        log=read(H/f'logs/{name}.json')
        path=H/f'weights/{name}.npz'
        assert log['design']==TAG and log['arm']==t and log['name']==name
    assert log['seed']==s and len(log['steps'])==32 and log['sha256']==digest(path)
    for epoch in range(2):
        steps=log['steps'][16*epoch:16*(epoch+1)]
        assert sorted(i for batch in steps for i in batch['idx'])==list(range(128))
        for n,step in enumerate(steps,16*epoch+1):
            assert step['step']==n and len(step['idx'])==8 and step['kd']==0 and step['loss']==step['ce']
            assert math.isfinite(step['loss']) and math.isfinite(step.get('grad',step.get('norm')))
    return log['sha256']
def check_pred(t,name,which,weight_id,tag=TAG):
    labels=set(D['tasks'][t]['labels'])
    allowed={norm(l) for l in labels}
    ref=D['tasks'][t]['rows']
    expected=ref[128:] if which!='selection' else ref[:D['cal']]
    a=csvrows(H/which/f'{t}__{name}.csv')
    assert len(a)==len(expected)
    for r,v in zip(a,sorted(expected,key=lambda z:z['index'])):
        assert r['target']==t and r['source']==name and r['design']==tag and r['sha256']==weight_id
        assert int(r['index'])==v['index'] and r['group']==v['group'] and r['gold']==v['gold'] and int(r['truncated'])==v['truncated']
        assert r['pred']==norm(r['pred']) and int(r['em'])==int(r['pred']==norm(v['gold']))
        assert r['forced'] in labels and int(r['forced_em'])==int(r['forced']==v['gold'])
        assert int(r['invalid'])==int(r['pred'] not in allowed)
        assert int(r['unfinished']) in (0,1) and 0<=float(r['nll'])<float('inf')
        assert math.isclose(float(r['nll']),-float(r['gold_logp'])/len(v['y']),abs_tol=1e-6,rel_tol=1e-7)
    return a

def audit(partial=False):
    assert len(ORDER)==len(set(ORDER))==15 and SEEDS==[7,27,47] and D['cal']==32
    assert D['protocol']==digest(H/'protocol.md') and set(D['old'])==set(ORDER[:-1])
    assert len({source_sha(k) for k in ORDER[:-1]})==14
    tasks={}; ncal=0; ntest=0; seen=set()
    for j,t in enumerate(ORDER):
        if partial and not (H/f'predictions/{t}__new47.csv').exists():continue
        prefix=ORDER[:j]; spec=D['tasks'][t]; rows=spec['rows']
        assert spec['n_test']==len(rows)-128 and 50<=spec['n_test']<=192
        for k in ['group','token_hash','prompt_hash']:assert len({r[k] for r in rows})==len(rows)
        assert sorted(set(r['gold'] for r in rows[:128]))==spec['labels']
        assert len(set(norm(x) for x in spec['labels']))==len(spec['labels'])
        for part in [rows[:128],rows[128:]]:assert len(set(r['index'] for r in part))==len(part)
        for s in prefix:
            assert len(D['old'][s])==2 and all(p.startswith(f'{ORDER.index(s)+1}-{s}/') for p in D['old'][s])
        cal={s:check_pred(t,s,'selection',source_sha(s)) for s in prefix}
        choice=read(H/f'selection/{t}.json')
        assert choice['design']==TAG and list(choice['cal'])==prefix
        for s,p in cal.items():
            assert sum(int(r['em']) for r in p)==choice['cal'][s]['correct']
            assert math.isclose(np.mean([float(r['nll']) for r in p]),choice['cal'][s]['nll'])
        pick=min(prefix,key=lambda s:(-sum(int(r['em']) for r in cal[s]),sum(float(r['nll']) for r in cal[s]),prefix.index(s))) if j else None
        assert pick==choice['chosen']
        shas={s:source_sha(s) for s in prefix}
        shas['base']=BHASH
        for v,s in zip(STUDENTS,SEEDS):
            shas[v]=check_student(t,s)
            assert shas[v] not in seen
            seen.add(shas[v])
        pred={s:check_pred(t,s,'predictions',h) for s,h in shas.items()}
        tasks[t]=(cal,pred,pick)
        ncal+=sum(map(len,cal.values())); ntest+=sum(map(len,pred.values()))
    if not partial:
        assert len(seen)==45 and ncal==3360 and ntest==28503
        assert len(list((H/'predictions').glob('*.csv')))==165
        assert len(list((H/'selection').glob('*.csv')))==105
    print('Verified',len(tasks),'tasks,',len(seen),'students,',ncal,'calibration and',ntest,'test predictions')
    return tasks
if __name__=='__main__':audit('--partial' in sys.argv)
