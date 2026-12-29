"""Check the saved measurements using only the Python standard library."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent

def read(name):
    with (HERE/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))

def check_or_write(name,rows):
    path=HERE/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    assert read(name)==[{key:str(v) for key,v in row.items()} for row in rows]

def routers():
    cv=read('cv')
    for b,m in [('all','full'),('64','OAS'),('16','OAS')]:
        a=[r for r in cv if (r['budget'],r['metric'])==(b,m)]
        n=Counter()
        loss=Counter()
        for row in a:
            n[row['task']]+=int(row['n_test'])
            loss[row['task']]+=int(row['errors'])
        assert sum(n.values())==55650 and len(n)==15
        print(b,m,sum(loss.values()),'macro (%)',100*mean(loss[t]/n[t] for t in n))
    q=lambda r:(r['task'],r['index'],r['prompt'])
    inputs=read('routes')
    assert list(map(q,inputs))==list(map(q,read('samples')))==list(map(q,read('embedding')))
    for r,e in zip(inputs,read('embedding')):
        r['embed']=e['embed']
    rows=read('answers')+read('extra')
    answers={q(r)+(r['expert'],):int(r['prediction']==r['gold']) for r in rows}
    assert len(answers)==len(rows)==3196
    assert all(answers[q(r)+(r['expert'],)]==int(r['em']) for r in rows)
    pairset={r['task'] for r in inputs if r['prompt']=='A'}
    assert len(pairset)==6
    for r in read('results'):
        scope=r['scope']
        keys=[z for z in inputs if z['prompt']==r['prompt'] and (scope=='all' or
              z['task'] in (pairset if scope=='pairs' else scope.split('+')))]
        assert len(keys)==int(r['n'])
        m=r['router']
        assert sum(z['task']!=z[m] for z in keys)==int(r['route_miss'])
        for mode in ['both','fixed']:
            def em(z,w):
                return answers[z['task'],z['index'],z['prompt'] if mode=='both' else 'original',z[w]]
            pairs=[(em(z,'task'),em(z,m)) for z in keys]
            for k,v in [('oracle',sum(a for a,b in pairs)),('em',sum(b for a,b in pairs)),
                        ('lost',pairs.count((1,0))),('fixed',pairs.count((0,1)))]:
                assert int(r[mode+'_'+k])==v
    h=read('history')
    assert len(h)==10560
    transitions=[]
    event={(q(r),r['router'],r['stage']):r for r in read('switches')}
    assert len(event)==439
    for m in ['maha','multi','sig']:
        track=defaultdict(list)
        errs=defaultdict(list)
        for r in h:
            k=q(r)
            traj=track[k]
            em=answers[k+(r[m],)]
            if traj and traj[-1][0]!=r[m]:
                s=event.pop((k,m,r['stage']))
                assert s['before']==traj[-1][0] and s['after']==r[m] and int(s['both_delta'])==em-traj[-1][1]
                assert int(s['new_wins'])==int(r[m]==r['added'])
            traj.append((r[m],em))
            errs[k].append(r[m]!=r['task'])
        for typ in ['original','changed']:
            keys=[k for k in track if (k[2]=='original')==(typ=='original')]
            switches=[r for r in read('switches') if r['router']==m and (r['prompt']=='original')==(typ=='original')]
            s=dict(router=m,condition=typ,trajectories=len(keys),comparisons=sum(len(track[k])-1 for k in keys),
                   ever_miss=sum(any(errs[k]) for k in keys),final_miss=sum(errs[k][-1] for k in keys),
                   transient=sum(bool(track[k][0][1] and track[k][-1][1] and any(not a for _,a in track[k])) for k in keys),
                   lost_inputs=len({(r['task'],r['index']) for r in switches if r['both_delta']=='-1'}))
            for name,subset in [('all',switches),('new',[r for r in switches if r['new_wins']=='1']),
                                ('old',[r for r in switches if r['new_wins']=='0'])]:
                s[name+'_switch']=len(subset)
                s[name+'_lost']=sum(r['both_delta']=='-1' for r in subset)
                s[name+'_gain']=sum(r['both_delta']=='1' for r in subset)
            assert sum(track[k][-1][1]-track[k][0][1] for k in keys)==s['all_gain']-s['all_lost']
            transitions.append(s)
            print(s)
    assert not event
    check_or_write('transitions',transitions)

def teachers():
    out=[]
    pairs=read('teacher_pairs')
    rows=read('support')
    assert len(pairs)==105 and sum(int(r['eligible']) for r in pairs)==35
    for t in read('teachers'):
        task=t['task']
        opts=[p['teacher'] for p in pairs if p['task']==task and int(p['eligible'])]
        assert sum(int(p['assigned']) for p in pairs if p['task']==task)==int(t['assigned'])
        if not int(t['assigned']):continue
        by=defaultdict(dict)
        selector={}
        train,ev={},{}
        for r in rows:
            if r['task']!=task:continue
            j=r['index']
            (train if r['split']=='cal' else ev)[j]=True
            assert 0<=float(r['kappa'])<=1
            assert r['teacher'] not in by[j]
            by[j][r['teacher']]=float(r['kappa'])
            selector[j]=r['selected']
        assert len(train)==12 and len(ev)==48 and len(by)==60
        assert all(set(m)==set(opts)|{'base'} for m in by.values())
        chosen=max(opts,key=lambda u:mean(by[j][u] for j in train))
        agg=lambda f:round(mean(f(j) for j in ev),8)
        d=dict(task=task,options=len(opts),used=int(t['unique']),fixed_teacher=chosen,n=len(ev),
               agree=sum(selector[j]==chosen for j in ev),
               selected=agg(lambda j:by[j][selector[j]]),fixed=agg(lambda j:by[j][chosen]),
               modal=agg(lambda j:by[j][t['modal_teacher']]),base=agg(lambda j:by[j]['base']),
               uniform=agg(lambda j:mean(by[j][u] for u in opts)),
               shuffled=agg(lambda j:mean(by[j][selector[k]] for k in ev)),
               best_per_row=agg(lambda j:max(by[j][u] for u in opts)))
        out.append(d)
        print(d)
    assert len(out)==10
    check_or_write('support_summary',out)
    for sub in [out,[v for v in out if v['options']>1],[v for v in out if v['used']>1]]:
        print(len(sub),{k:round(mean(r[k] for r in sub),5) for k in ['selected','fixed','modal','base','uniform','shuffled','best_per_row']})

if __name__=='__main__':
    routers()
    teachers()
