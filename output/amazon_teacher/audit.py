"""Cross-check all 60 student records. --partial validates finished triplets while jobs run."""
from pathlib import Path
import csv, json, hashlib, math, sys
import numpy as np

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'yelp_amazon'
AG=HERE.parent/'ag128'
LABELS=['very negative','negative','neutral','positive','very positive']
ARMS=['none','base','yelp']
DRAWS=[f'D{k}' for k in range(1,6)]
SEEDS=[7,27,47]
LEGACY=[7,17,27,37,47]

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(file,rows):
    with (HERE/file).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def design():
    d=load(HERE/'design.json')
    old=load(PREV/'design.json')
    assert d['previous']==digest(PREV/'design.json') and d['protocol']==digest(HERE/'protocol.md')
    assert d['mass']==old['mass'] and d['sources']==old['adapter_hashes']
    prev=load(AG/'amazon.json')['rows']
    fresh=load(PREV/'confirm_rows.json')
    assert d['rows']['D0']==prev[:128]
    assert set(d['rows'])==set(DRAWS+['holdout','D0'])
    new=[r for key,v in d['rows'].items() if key!='D0' for r in v]
    assert len({r['token_hash'] for r in new})==1024
    for k in ('group','index','prompt_hash'):
        assert len({r[k] for r in new+prev+fresh})==1536
    for draw in ['D0']+DRAWS:
        assert len(d['rows'][draw])==128 and len({r['gold'] for r in d['rows'][draw]})==5
        seeds=LEGACY if draw=='D0' else SEEDS
        assert list(d['masks'][draw])==list(map(str,seeds))
        for seed in seeds:
            w=np.array(d['masks'][draw][str(seed)])
            assert len(w)==128 and w.min()>=0 and np.count_nonzero(w)==64
            assert abs(w.sum()/8-d['mass'])<1e-10
            expect=np.random.default_rng(900000+1000*int(draw[1:])+seed).permutation(128)[:64]
            np.testing.assert_array_equal(np.flatnonzero(w),np.sort(expect))
            if draw=='D0':assert list(w)==old['masks'][str(seed)]['rnd50']['weights']
            else:assert np.all(w[w>0]==d['mass']/8)
    return d,dict(original=prev[128:],confirm=fresh,new=d['rows']['holdout'])

def check_predictions(pred,reference,sha):
    assert len(pred)==len(reference)
    a=sorted(pred,key=lambda r:int(r['index']))
    for r,t in zip(a,sorted(reference,key=lambda r:r['index'])):
        assert int(r['index'])==t['index'] and r['group']==t['group'] and r['sha256']==sha
        assert r['gold']==t['gold'] and int(r['truncated'])==t['truncated']
        assert int(r['em'])==int(r['pred']==r['gold']) and int(r['invalid'])==int(r['pred'] not in LABELS)
        assert r['forced'] in LABELS and int(r['forced_em'])==int(r['forced']==r['gold'])
        assert 0<=float(r['nll'])<float('inf') and float(r['nll'])==float(-np.float32(r['gold_logp'])/len(t['y']))
    return a

def check_log(home,name,seed,arm,mask):
    rec=load(home/f'logs/{name}.json')
    assert rec['name']==name and rec['seed']==seed and rec['design']==digest(home/'design.json')
    assert rec['sha256']==digest(home/f'weights/{name}.npz')
    assert len(rec['steps'])==32 and name==f"{seed}-{rec['arm']}"
    w=np.array(mask if arm!='none' else [0.]*128,dtype=np.float32)
    for j in range(2):
        steps=rec['steps'][16*j:16*(j+1)]
        assert sorted(i for x in steps for i in x['idx'])==list(range(128))
        assert abs(sum(x['weight_sum'] for x in steps)-sum(map(float,w))/8)<1e-7
        for k,x in enumerate(steps):
            idx=x['idx']
            assert x['step']==16*j+k+1 and len(idx)==8 and x['active']==np.count_nonzero(w[idx])
            assert abs(x['weight_sum']-w[idx].astype(float).sum()/8)<1e-7
            assert x['grad']>0 and np.isfinite(x['grad']) and np.isfinite(x['loss'])
            assert math.isclose(x['loss'],x['ce']+x['kd'],abs_tol=5e-6)
            if x['active']==0:assert x['kd']==0
    return rec

def get_triplet(draw,seed,d,refs):
    records={}; preds={}
    w=d['masks'][draw][str(seed)]
    for arm in ARMS:
        reuse=draw=='D0' and arm!='base'
        home=PREV if reuse else HERE
        tag=('rnd50' if arm=='yelp' else 'none') if reuse else draw+'_'+arm
        name=f'{seed}-{tag}'
        rec=check_log(home,name,seed,arm,w)
        records[arm]=rec
        parts=['original','confirm'] if draw=='D0' else ['new']
        if reuse:
            data={'original':read(home/f'predictions/{name}.csv'),'confirm':read(home/f'confirm/{name}.csv')}
        else:
            pred=read(home/f'predictions/{name}.csv')
            assert set(r['split'] for r in pred)==set(parts)
            data={split:[r for r in pred if r['split']==split] for split in parts}
        preds[arm]={k:check_predictions(data[k],refs[k],rec['sha256']) for k in parts}
    assert len({r['init'] for r in records.values()})==1
    for k in range(32):
        steps=[records[a]['steps'][k] for a in ARMS]
        assert steps[0]['idx']==steps[1]['idx']==steps[2]['idx']
        assert steps[1]['weight_sum']==steps[2]['weight_sum']
        if not k:assert len({x['ce'] for x in steps})==1
    return records,preds

def audit(partial=False):
    d,refs=design()
    allpred={}; records=[]; hashes=set()
    for draw in ['D0']+DRAWS:
        for seed in (LEGACY if draw=='D0' else SEEDS):
            last='base' if draw=='D0' else 'yelp'
            if partial and not (HERE/f'predictions/{seed}-{draw}_{last}.csv').exists():continue
            recs,preds=get_triplet(draw,seed,d,refs)
            allpred[draw,seed]=preds
            for arm,rec in recs.items():
                assert rec['sha256'] not in hashes
                hashes.add(rec['sha256'])
                steps=rec['steps']
                mean=lambda k:float(np.mean([step[k] for step in steps]))
                records.append(dict(draw=draw,seed=seed,arm=arm,checkpoint=rec['name'],sha256=rec['sha256'],
                    reused=int(draw=='D0' and arm!='base'),examples_per_epoch=sum(z['active'] for z in steps[:16]),
                    coeff_per_epoch=sum(z['weight_sum'] for z in steps[:16]),steps_without_kd=sum(z['active']==0 for z in steps),
                    clipped=sum(z['grad']>1 for z in steps),mean_ce=mean('ce'),mean_kd=mean('kd'),mean_grad=mean('grad'),
                    first_ce=steps[0]['ce'],first_kd=steps[0]['kd'],duration_s=rec['duration'],
                    kd_epoch1=float(np.mean([x['kd'] for x in steps[:16]])),
                    kd_epoch2=float(np.mean([x['kd'] for x in steps[16:]])),
                    ce_epoch1=float(np.mean([x['ce'] for x in steps[:16]])),
                    ce_epoch2=float(np.mean([x['ce'] for x in steps[16:]]))))
    print('Verified',len(hashes),'student checkpoints and',sum(len(a) for p in allpred.values() for v in p.values() for a in v.values()),'predictions')
    if not partial:
        assert len(hashes)==60 and len(records)==60 and sum(x['reused'] for x in records)==10
        assert len({h for draw in ['D0']+DRAWS for h in load(HERE/f'teachers/{draw}.json').values()})==12
        save('training.csv',records)
    return allpred,refs

if __name__=='__main__':audit('--partial' in sys.argv)
