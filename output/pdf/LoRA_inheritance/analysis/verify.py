"""Audit the published contrasts with no external dependencies."""
import csv
from pathlib import Path
from statistics import mean
D = Path(__file__).resolve().parent

def read(name):
    with (D / (name + '.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def check(a,b):
    assert abs(a-b) < 1e-9, (a,b)

fits, contrasts, warm, effects, shift = map(read,['fits','contrasts','warm','warm_effects','shift'])
assert len(fits) == 240 and len(contrasts) == 96
assert len(set((r['task'],r['n'],r['seed'],r['draw'],r['model']) for r in fits)) == 240
for r in contrasts:
    part = [p for p in fits if p['task']==r['task'] and p['n']==r['n']]
    key = 'acc' if r['outcome']=='acc_gain' else 'squared_error'
    def avg(m):
        v=[float(p[key]) for p in part if p['model']==m]
        assert len(v)==4
        return mean(v)
    check((avg('label+S') - avg(r['vs'])) * (1 if key=='acc' else -1),float(r['mean']))
    assert float(r['lo'])<=float(r['mean'])<=float(r['hi'])
u=[r for r in contrasts if r['vs']=='label' and r['outcome']=='acc_gain']
assert len(u)==12 and sum(float(r['mean'])>0 for r in u)==11
assert len(warm)==20 and len(effects)==120
for r in warm:
    for m in ('acc','nll'):
        for a in ('H','I','D'):
            delta=(float(r['W_'+m])-float(r[a+'_'+m]))*(1 if m=='acc' else -1)
            check(delta,float(r['gain_'+m+'_'+a]))
            e,=[q for q in effects if all(q[v]==r[v] for v in ('t','scope','n','m')) and q['metric']==m and q['vs']==a]
            check(delta,float(e['mean']))
        check(min(float(r['gain_'+m+'_'+a]) for a in ('H','I')),float(r['min_'+m]))
subset=[r for r in warm if r['scope']=='common']
assert len(subset)==16
for m,ind,both in [('acc',12,2),('nll',10,4)]:
    assert sum(float(r['gain_'+m+'_I'])>0 for r in subset)==ind
    assert sum(float(r['min_'+m])>0 for r in subset)==both
    print(m,'above independent',ind,'above both',both)
assert {(r['t'],int(r['n'])) for r in subset if float(r['min_acc'])>0}=={('cb',16),('cb',64)}
assert not any(float(r['min_acc'])>0 for r in warm if r['scope']=='full')
assert len(shift)==16
for r in shift:
    assert all(0<=float(r[k])<=100 for k in ['pre_linear','unchanged_linear','post_linear'])
print('All aggregate checks passed.')

