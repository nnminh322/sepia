"""Validate the within-label shuffle and inspect the five label types separately."""
from audit import *
from summarize import analyze,report
import statistics

OUT=HERE/'shuffle'
def check():
    d,refs=design()
    s=load(OUT/'design.json')
    assert s['design']==digest(HERE/'design.json') and s['protocol']==digest(HERE/'placebo.md')
    allpred,_=audit()
    runs=[]; training=[]
    partial='--partial' in sys.argv
    hashes=set(r['sha256'] for r in read(HERE/'training.csv'))
    for draw in DRAWS:
        for seed in SEEDS:
            key=f'{seed}-{draw}_shuffle'
            path=OUT/f'predictions/{key}.csv'
            if partial and not path.exists(): continue
            rows=d['rows'][draw]
            w=d['masks'][draw][str(seed)]
            donor=s['maps'][draw][str(seed)]
            assert sorted(donor)==list(range(128))
            assert sum(i!=j for i,j in enumerate(donor))==64
            for i,j in enumerate(donor):
                assert bool(w[i])==(i!=j) and w[i]==w[j] and rows[i]['y']==rows[j]['y'] and rows[i]['gold']==rows[j]['gold']
            rec=check_log(OUT,key,seed,'shuffle',w)
            assert rec['sha256'] not in hashes
            hashes.add(rec['sha256'])
            orig=load(HERE/f'logs/{seed}-{draw}_yelp.json')
            assert rec['init']==orig['init'] and rec['steps'][0]['ce']==orig['steps'][0]['ce']
            for u,v in zip(orig['steps'],rec['steps']):
                assert u['idx']==v['idx'] and u['weight_sum']==v['weight_sum'] and u['active']==v['active']
            pred=check_predictions(read(path),refs['new'],rec['sha256'])
            allpred[draw,seed]['shuffle']={'new':pred}
            runs.append(dict(split='new',draw=draw,seed=seed,arm='shuffle',**report(pred)))
            steps=rec['steps']
            training.append(dict(draw=draw,seed=seed,arm='shuffle',checkpoint=key,sha256=rec['sha256'],
                     coeff_per_epoch=sum(r['weight_sum'] for r in steps[:16]),
                     kd_epoch1=statistics.mean(r['kd'] for r in steps[:16]),
                     kd_epoch2=statistics.mean(r['kd'] for r in steps[16:])))
    print('Additional shuffle checks',len(runs),'students,',sum(r['n'] for r in runs),'predictions')
    if partial:return
    assert len(runs)==15 and len(hashes)==75
    save('shuffle/runs.csv',runs)
    save('shuffle/training.csv',training)
    order=['none','shuffle','yelp']
    comparisons=[('yelp','shuffle'),('yelp','none'),('shuffle','none')]
    tables=analyze(allpred,DRAWS,SEEDS,'new',order,comparisons)
    for name,table in zip(['summary','contrasts','pairs','blocks'],tables):save('shuffle/'+name+'.csv',table)
    groups=[]
    for arm in ARMS+['shuffle','teacher_yelp','teacher_base']:
        if arm.startswith('teacher_'):
            records=read(HERE/('teachers/'+arm.split('_')[1]+'.csv'))
            repeat=1
        else:
            records=[r for draw in DRAWS for s in SEEDS for r in allpred[draw,s][arm]['new']]
            repeat=len(DRAWS)*len(SEEDS)
        for name,labels in [('very',LABELS[::4]),('other',LABELS[1:4])]+[(l,[l]) for l in LABELS]:
            gold=[r for r in records if r['gold'] in labels]
            pred=sum(r['pred'] in labels for r in records)
            groups.append(dict(arm=arm,group=name,cases=len(gold)//repeat,predicted=pred,
                         prediction_share=100*pred/len(records),**report(gold)))
    save('label_groups.csv',groups)
    for r in tables[1]:
        if r['metric']=='em_pp':print(r['contrast'],r['delta'],r['boot_lo95'],r['boot_hi95'])
if __name__=='__main__':check()
