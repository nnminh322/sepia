"""Validate all observations and pair training seeds. Standard library only."""
import math,hashlib,csv,json,statistics,sys
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
AG=HERE.parent/'ag128'
SEEDS=[7,17,27,37,47]
GRID=['none','rnd25','sig25','rnd50','sig50','rnd75','sig75','all']
CORE=['none','rnd50','sig50','all']
MAIN=[('sig50','rnd50'),('sig50','all'),('rnd50','all'),('sig50','none'),('rnd50','none'),('all','none')]
OTHER=[('sig25','rnd25'),('sig75','rnd75')]+[(k,m) for k in ['sig25','rnd25','sig75','rnd75'] for m in ['none','all']]
def js(file):return json.loads((HERE/file).read_text())
def read(file):
    with (HERE/file).open(newline='') as f:return list(csv.DictReader(f))
def save(file,data):
    with (HERE/file).open('w',newline='') as f:
        w=csv.DictWriter(f,list(data[0]))
        w.writeheader()
        w.writerows(data)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def avg(xs):return statistics.mean(xs)
def fmt(x):return round(x,7)
def rate(arm):return {'none':0,'all':100}.get(arm) if arm in ['none','all'] else int(arm[3:])
def design():
    d=js('design.json'); assert d['seeds']==SEEDS
    seq=read('scores_train.csv')
    prev=js(AG/'amazon.json')['rows']
    assert [int(r['index']) for r in seq]==[r['index'] for r in prev[:128]]
    assert len({r['group'] for r in prev+js('confirm_rows.json')})==512
    assert len({r['index'] for r in prev+js('confirm_rows.json')})==512
    assert d['teacher']=='yelp'
    # Recovery of the effective coefficient budget under the previous gate denominator.
    old=js(AG/'amazon_kd.json')['assignments']
    logs=js(AG/'amazon-7-F.json')['steps']
    mass=sum(sum(old[i]['coef']['F'] for i in z['idx'])/sum(bool(old[i]['F']) for i in z['idx']) for z in logs[:16])
    assert math.isclose(mass,d['mass'])
    top=sorted(range(128),key=lambda i:-float(seq[i]['yelp_margin']))
    assert set(top[:64])=={i for i,r in enumerate(seq) if r['sigroute_F']=='yelp'}
    for seed in SEEDS:
        sets={}
        for k in GRID:
            m=d['masks'][str(seed)][k]
            w=m['weights']
            assert len(w)==128 and min(w)>=0
            selected={i for i,v in enumerate(w) if v>0}
            sets[k]=selected
            assert len(selected)==128*rate(k)//100 and m['rate']==rate(k)
            assert math.isclose(sum(w)/8,mass if selected else 0.,abs_tol=1e-9)
            if k.startswith('sig'):assert selected==set(top[:len(selected)])
            factors=[w[i]/float(seq[i]['raw']) for i in selected]
            if factors:assert max(factors)-min(factors)<1e-10
        for name in ['sig','rnd']:assert sets[name+'25']<sets[name+'50']<sets[name+'75']
    for pct in ['25','50','75']:
        for method,n in [('rnd',5),('sig',1)]:
            assert len({tuple(d['masks'][str(s)][method+pct]['weights']) for s in SEEDS})==n
    return d
def check_log(seed,arm,d,order,init):
    name=f'{seed}-{arm}'
    rec=js('logs/'+name+'.json')
    assert (seed,arm)==(rec['seed'],rec['arm'])
    assert rec['design']==digest(HERE/'design.json')
    assert digest(HERE/'weights'/(name+'.npz'))==rec['sha256']
    steps=rec['steps']; assert len(steps)==32
    assert init==rec['init']
    w=d['masks'][str(seed)][arm]['weights']
    assert [r['idx'] for r in steps]==order
    for step,r in enumerate(steps,1):
        assert len(r['idx'])==8 and step==r['step']
        assert r['active']==sum(w[i]>0 for i in r['idx'])
        assert math.isclose(r['weight_sum'],sum(w[i] for i in r['idx'])/8,abs_tol=1e-7)
        assert math.isclose(r['ce']+r['kd'],r['loss'],abs_tol=2e-6)
        if not r['active']:assert r['kd']==0.
        assert math.isfinite(r['grad'])
    for start in [0,16]:
        ep=steps[start:start+16]
        assert sorted(i for r in ep for i in r['idx'])==list(range(128))
        assert sum(r['active'] for r in ep)==rate(arm)*128//100
        assert math.isclose(sum(r['weight_sum'] for r in ep),d['mass'] if rate(arm) else 0.,abs_tol=1e-7)
    return dict(seed=seed,arm=arm,rate=rate(arm),n=rate(arm)*128//100,
                sum_coeff_epoch=round(sum(r['weight_sum'] for r in steps)/2,10),
                kd_term=fmt(avg(r['kd'] for r in steps)),supervised=fmt(avg(r['ce'] for r in steps)),
                empty_steps=sum(r['active']==0 for r in steps),clipped=sum(r['grad']>1 for r in steps),
                time=fmt(rec['duration']),sha256=rec['sha256'])
def predictions(seed,arm,split,sha,hold):
    a=read(f'{split}/{seed}-{arm}.csv')
    assert len(a)==len(hold)==192
    possible={'very negative','negative','neutral','positive','very positive'}
    for row,source in zip(a,hold):
        assert (int(row['seed']),row['arm'],row['sha256'])==(seed,arm,sha)
        assert (int(row['index']),row['group'],row['gold'])==(source['index'],source['group'],source['gold'])
        assert int(row['em'])==(row['pred']==row['gold'])
        assert int(row['forced_em'])==(row['forced']==row['gold'])
        assert int(row['invalid'])==(row['pred'] not in possible)
        assert math.isfinite(float(row['nll'])) and abs(float(row['nll'])*len(source['y'])+float(row['gold_logp']))<1e-4
    return a
def metric(split,seed,arm,a):
    n=len(a)
    total=lambda k:sum(int(r[k]) for r in a)
    return dict(split=split,seed=seed,arm=arm,rate=rate(arm),n=n,correct=total('em'),em=fmt(100*total('em')/n),
                nll=fmt(avg(float(z['nll']) for z in a)),forced=fmt(100*total('forced_em')/n),
                invalid=total('invalid'),unfinished=total('unfinished'))
def summary(split,arm,x):
    em=[r['em'] for r in x]; nll=[r['nll'] for r in x]
    return dict(split=split,arm=arm,rate=rate(arm),mean=fmt(avg(em)),sd=fmt(statistics.stdev(em)),
                min_em=min(em),max_em=max(em),without7=fmt(avg(em[1:])),nll=fmt(avg(nll)),forced=fmt(avg(r['forced'] for r in x)),
                **{f'seed{s}':v for s,v in zip(SEEDS,em)})
def compare(split,a,b,px):
    diffs=[]; nll=[]; wins=losses=0
    for seed in SEEDS:
        d=[]
        for x,y in zip(px[split,seed,a],px[split,seed,b]):
            assert x['index']==y['index']
            d.append(int(x['em'])-int(y['em']))
            nll.append(float(x['nll'])-float(y['nll']))
        wins+=d.count(1);losses+=d.count(-1)
        diffs.append(avg(d)*100)
    mean=avg(diffs); sd=statistics.stdev(diffs)
    half=2.7764451051977987*sd/math.sqrt(5)
    return dict(split=split,contrast=a+'-'+b,mean=fmt(mean),sd=fmt(sd),low=fmt(mean-half),high=fmt(mean+half),
                win=sum(v>0 for v in diffs),tie=diffs.count(0),loss=sum(v<0 for v in diffs),without7=fmt(avg(diffs[1:])),
                fixed=wins,broken=losses,nll_delta=fmt(avg(nll)),**{f'seed{s}':fmt(v) for s,v in zip(SEEDS,diffs)})
def main(partial=False):
    d=design()
    logs=[]
    for seed in SEEDS:
        rec=js(f'logs/{seed}-none.json')
        order=[r['idx'] for r in rec['steps']]
        for arm in GRID:
            logs.append(check_log(seed,arm,d,order,rec['init']))
    assert len({r['sha256'] for r in logs})==40
    assert len({js(f'logs/{s}-none.json')['init'] for s in SEEDS})==5
    save('training.csv',logs)
    hold={'predictions':sorted(js(AG/'amazon.json')['rows'][128:],key=lambda r:r['index'])}
    if not partial:hold['confirm']=sorted(js('confirm_rows.json'),key=lambda r:r['index'])
    pp={}; points=[]; arms=[]; contrasts=[]; labels=[]
    for split,rows in hold.items():
        for arm in GRID:
            subset=[]
            for seed in SEEDS:
                sha=next(r['sha256'] for r in logs if (r['seed'],r['arm'])==(seed,arm))
                a=predictions(seed,arm,split,sha,rows)
                pp[split,seed,arm]=a
                subset.append(metric(split,seed,arm,a))
                for v in sorted({r['gold'] for r in a}):
                    labels.append(dict(split=split,seed=seed,arm=arm,label=v,gold=sum(r['gold']==v for r in a),
                                  pred=sum(r['pred']==v for r in a),right=sum(r['gold']==v==r['pred'] for r in a)))
            points+=subset
            arms.append(summary(split,arm,subset))
        contrasts.extend(compare(split,a,b,pp) for a,b in MAIN+OTHER)
    assert all(a['pred']==b['pred'] for a,b in zip(pp['predictions',7,'none'],read(AG/'amazon-7-B.csv')))
    for name,data in [('runs',points),('summary',arms),('contrasts',contrasts),('by_label',labels)]:save(name+'.csv',data)
    print('Verified',len(logs),'student checkpoints and',sum(len(v) for v in pp.values()),'predictions.')
    for a in arms:print(a['split'],a['arm'],round(a['mean'],2),round(a['sd'],2),round(a['nll'],4))
if __name__=='__main__':main('--main-only' in sys.argv)
