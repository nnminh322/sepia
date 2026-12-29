"""Standalone verification from ID predictions, no T5, source text or ML libraries."""
import csv, math
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
def read(k):
    with (H/(k+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def main():
    total=0
    for d in ('bank','clinc','super','wnut','mams'):
        ix=read(d+'_index')
        for key in ['body_hash','input_hash']:
            assert not {r[key] for r in ix if r['split']=='train'}&{r[key] for r in ix if r['split']=='test'}
        for fname,pname in [('results','pred'),('sig','sig_pred')]+([('prompt_results','prompt_pred')] if d in ('wnut','mams') else []):
            preds=read(d+'_'+pname)
            for p in preds:
                r=ix[int(p['row'])]
                assert (r['split'],r['task'],r['idx'],r['view'])==('test',p['gold'],p['idx'],p['view'])
            for q in read(d+'_'+fname):
                sel=[p for p in preds if p['fit']==q['fit'] and p['view']==q['view']]
                assert len(set(p['row'] for p in sel))==len(sel)==int(q['n'])
                col=q['feature']+'_'+q['rule']
                ok=[p['gold']==p[col] for p in sel]
                count=Counter(p['gold'] for p in sel)
                assert sum(ok)==int(q['correct']) and math.isclose(100*sum(ok)/len(ok),float(q['accuracy']),abs_tol=1.e-8)
                assert math.isclose(100*sum(z/count[p['gold']] for z,p in zip(ok,sel))/len(count),float(q['macro']),abs_tol=1.e-8)
                if q['pair_both']:
                    for a,b in zip(sel[::2],sel[1::2]):
                        i,j=ix[int(a['row'])],ix[int(b['row'])]
                        assert a['idx']==b['idx'] and i['gold']!=j['gold'] and i['task']==j['other']
                    assert math.isclose(200*sum(a and b for a,b in zip(ok[::2],ok[1::2]))/len(ok),float(q['pair_both']),abs_tol=1.e-8)
                total+=1
        if d in ('mams','wnut'):
            cs=read(d+'_competition_rows')
            for r in read(d+'_competition'):
                sub=[t for t in cs if all(t[k]==r[k] for k in ('feature','metric','competitor'))]
                assert len(sub)==int(r['n'])
                for m in ('before','after','lost','recovered','added_wins'):
                    assert math.isclose(sum(float(t[m]) for t in sub)/len(sub),float(r[m]),abs_tol=1.e-8)
        else:
            for r in read('streams'):
                if r['dataset']!=d or int(r['step'])!=len(set(q['task'] for q in ix)):continue
                fixed=next(q for q in read(d+'_results') if q['fit']==r['fit']==q['view'] and q['feature']=='all24' and q['rule']==r['method'])
                assert math.isclose(float(r['overall']),float(fixed['accuracy']))
    print('Validated',total,'metric rows plus split, pair, stream and competition checks.')
if __name__=='__main__':main()
