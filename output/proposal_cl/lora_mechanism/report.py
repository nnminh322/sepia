"""Paired summaries. All O4 sets and training records are reused read-only."""
from pilot import *
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def mean(rows,k):return np.mean([float(r[k]) for r in rows])
def space_summary():
    rows=read(P/'geometry.csv')
    out=[]
    for g in ('all','enc','cross','self'):
        sel=[a for a in rows if a['block']==g]
        for title,fn in [
            ('same task, different seeds',lambda r:r['src']==r['dst']),
            ('different tasks, same seed',lambda r:r['seed1']==r['seed2']),
            ('different tasks, different seeds',lambda r:r['src']!=r['dst'] and r['seed1']!=r['seed2']),
            ('same labels, different tasks',lambda r:r['src']!=r['dst'] and r['seed1']!=r['seed2'] and d['tasks'][r['src']]['labels']==d['tasks'][r['dst']]['labels']),
            ('disjoint labels, different tasks',lambda r:r['seed1']!=r['seed2'] and not set(d['tasks'][r['src']]['labels'])&set(d['tasks'][r['dst']]['labels']))]:
            a=[r for r in sel if fn(r)]
            out.append(dict(block=g,pair=title,n=len(a),**{k:mean(a,k) for k in ['row','col','change','cos']}))
        for u,t in [('yelp','sst2'),('mnli','sst2'),('yelp','amazon'),('mnli','rte'),('wic','boolq'),('imdb','sst2')]:
            a=[r for r in sel if r['src']==u and r['dst']==t and r['seed1']!=r['seed2']]
            out.append(dict(block=g,pair=u+' -> '+t,n=len(a),**{k:mean(a,k) for k in ['row','col','change','cos']}))
    save(P/'spaces.csv',out)
def gate_summary():
    rows=read(P/'gates.csv');out=[]
    for t in d['order'][:10]:
        for m in ['margin','vocab']:
            tt=[r for r in rows if r['source']==t and r['measure']==m]
            for g in ['all','enc','cross','self']:
                sub=[r for r in tt if g=='all' or r['block']==g]
                def eff(data):return sum(float(r['derivative']) for r in data)/3
                v=[3*eff([r for r in sub if int(r['seed'])==s]) for s in seeds]
                out.append(dict(source=t,measure=m,block=g,avg=np.mean(v),seed7=v[0],seed27=v[1],seed47=v[2],**{k:eff([r for r in sub if r['proj']==k]) for k in 'qv'},**{f'layer{i+1}_{i+8}':eff([r for r in sub if i<int(r['layer'])<=i+8]) for i in [0,8,16]}))
    save(P/'gate_summary.csv',out)
def main():
    space_summary()
    if (P/'gates.csv').exists():gate_summary()
    routes=read(P/'routes.csv')
    assert len(routes)==192*5 and all(q['pred']=='sst2' for q in routes)
    routeids={int(q['index']) for q in routes}
    res=[];report=[];score={}
    for arm in ['ind','A','randomA','otherA','B','randomB','otherB','all','enc','cross','self']:
        if arm!='ind' and not all((P/'predictions'/f'{s}-{arm}.csv').exists() for s in seeds):continue
        a=[]
        for s in seeds:
            if arm=='ind':
                pred=read(D/'predictions'/f'sst2__new{s}.csv');rec=log('sst2',s)
                assert all(r['sha256']==rec['sha256'] for r in pred)
            else:
                pred=read(P/'predictions'/f'{s}-{arm}.csv');rec=json.loads((P/'logs'/f'{s}-{arm}.json').read_text())
                assert digest(P/'weights'/f'{s}-{arm}.npz')==rec['sha256']
            pr={int(v['index']):v for v in pred}
            assert set(pr)==routeids and len(pred)==len(pr)==192
            for q in datasets['sst2'][128:]:
                assert pr[q['index']]['group']==q['group'] and pr[q['index']]['gold']==q['gold']
            steps=rec['steps']
            assert len(steps)==32 and [q['idx'] for q in steps]==[q['idx'] for q in log('sst2',s)['steps']]
            if arm in ['A','B','otherA','otherB','randomA','randomB']:assert abs(steps[0]['ce']-log('sst2',s)['steps'][0]['ce'])<1e-5
            score[arm,s]=np.array([int(pr[k]['em']) for k in sorted(pr)])
            row=dict(arm=arm,seed=s,oracle=100*mean(pred,'em'),auto=100*mean(pred,'em'),invalid=100*mean(pred,'invalid'),forced=100*mean(pred,'forced_em'),nll=mean(pred,'nll'),train1=steps[0]['ce'],train1_8=mean(steps[:8],'ce'),train9_16=mean(steps[8:16],'ce'),train17_32=mean(steps[16:],'ce'))
            res.append(row);a.append(row)
        report.append(dict(arm=arm,**{f'seed{s}':v['oracle'] for s,v in zip(seeds,a)},**{k:mean(a,k) for k in row if k not in ['arm','seed']}))
    save(P/'per_seed.csv',res);save(P/'summary.csv',report)
    contrasts=[]
    for a in [r['arm'] for r in report if r['arm']!='ind']:
        for b in ['ind']+(['random'+a,'other'+a] if a in ['A','B'] else []):
            if (b,7) not in score:continue
            diffs=100*np.stack([score[a,s]-score[b,s] for s in seeds])
            draws=np.random.default_rng(2026).choice(diffs.mean(0),(10000,192)).mean(1)
            contrasts.append(dict(arm=a,ref=b,delta=diffs.mean(),lo=np.percentile(draws,2.5),hi=np.percentile(draws,97.5),wins=int((diffs.mean(1)>0).sum()),rescued=int((diffs>0).sum()),lost=int((diffs<0).sum())))
    save(P/'paired.csv',contrasts)
if __name__=='__main__':main()
