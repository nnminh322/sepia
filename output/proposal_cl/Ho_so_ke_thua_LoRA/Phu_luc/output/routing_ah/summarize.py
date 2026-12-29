"""Internal checks, trajectory, paired contrasts. The unit of SD is the stream."""
from common import *
from collections import defaultdict
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def avg(rows,k):return np.mean([float(x[k]) for x in rows])
def main(dslist):
    summary=[];byrun=[];contrast=[];paths=[];drops=[];diags=[];protocol={};rivals=[]
    for ds in dslist:
        data=dict(np.load(Z/f'{ds}.npz'));data.pop('z')
        protocol[ds]={}
        matched=read(f'matched_{ds}.csv');refresh=read(f'refresh_{ds}.csv')
        cls_deltas=[]
        for r in range(6 if ds=='clinc' else 5):
            s=Stream(ds,data,r)
            protocol[ds][r]=data['labels'][s.order].reshape(s.t,s.b).tolist()
            heads=None;final=defaultdict(list);acc={}
            for mode in ['fixed','att','joint']+(['pair','marker','diff','jpair'] if ds=='few' else []):
                name=f'{mode}_{ds}{r}'
                d=np.load(OUT/(name+'.npz'))
                assert np.array_equal(d['truth'],s.v) and np.array_equal(d['idx'],s.i)
                assert np.array_equal(d['order'],s.order)
                if heads is None:heads=d['forced']
                assert np.array_equal(heads,d['forced']) and np.array_equal(heads//s.b,s.g)
                for rec in read(name+'.csv'):
                    m=rec['method'];step=int(rec['step'])
                    assert int(rec['run'])==r and int(rec['n'])==sum(s.g<step)
                    if mode=='fixed' and m=='J':continue
                    paths.append(rec)
                    if step!=s.t:continue
                    p=d[m+'_'+rec['seed']];route=p//s.b==s.g
                    correct=route&(heads==s.v)
                    for key,val in dict(ID=route,end=correct,flat=p==s.v,oracle=heads==s.v).items():
                        assert abs(pct(val)-float(rec[key]))<1e-7
                    final[m].append(rec);acc[m]=correct
                    if mode=='joint':
                        old=np.load(OUT/f'fixed_{ds}{r}.npz')['J_-1']
                        joint_disagreement=int((old!=p).sum())
                        joint_change=pct(correct)-pct((old//s.b==s.g)&(heads==s.v))
                if mode=='jpair':continue
                for rec in read(name+'_drop.csv'):
                    assert abs(float(rec['drop'])-float(rec['rescoring'])-float(rec['added_candidates']))<1e-7
                    assert abs(float(rec['drop'])-float(rec['lost'])+float(rec['rescued']))<1e-7
                    drops.append(rec)
            for m,vals in final.items():
                assert len(vals)==(3 if m in 'EFG' else 1)
                byrun.append(dict(**s.meta(),method=m,**{k:avg(vals,k) for k in ['ID','end','flat','later_flat','later_end']},within_SD=np.std([float(x['end']) for x in vals],ddof=1) if len(vals)>1 else 0))
            b=acc['B'];j=acc['J']
            diff=100*(j.astype(float)-b)
            contrast.append(dict(**s.meta(),J_minus_B=diff.mean(),J_fit_disagree=joint_disagreement,J_fit_change=joint_change,J_only=int((j&~b).sum()),B_only=int((b&~j).sum()),both_wrong=int((~b&~j).sum()),H_minus_B=pct(acc['H'])-pct(b),H_minus_J=pct(acc['H'])-pct(j),E_wins_later=sum(float(v['later_flat'])>float(final['B'][0]['later_flat']) for v in final['E'])))
            if r<5:cls_deltas.append(np.bincount(data['y'][s.i],weights=diff)/np.bincount(data['y'][s.i]))
        print('\n',ds)
        for m in sorted(set(v['method'] for v in byrun if v['dataset']==ds)):
            v=[q for q in byrun if q['dataset']==ds and q['method']==m and q['run']<5]
            a=[q for q in drops if q['dataset']==ds and q['method']==m and int(q['run'])<5]
            assert len(v)==5
            w=dict(dataset=ds,method=m,**{k:avg(v,k) for k in ['end','ID','flat','later_flat','later_end','within_SD']},SD_orders=np.std([q['end'] for q in v],ddof=1),run0=v[0]['end'],**{k:avg(a,k) if a else '' for k in ['drop','rescoring','added_candidates','flat_drop']})
            summary.append(w)
            print(m,*[round(w[k],3) if w[k]!='' else '-' for k in ['end','SD_orders','ID','run0','drop','rescoring','added_candidates','later_flat']])
        delta=np.mean(cls_deltas,0)
        boot=np.random.default_rng(2026).choice(delta,(10000,len(delta))).mean(1)
        pro=read(f'proximity_{ds}.csv')
        ref=[v for v in refresh if int(v['run'])<5]
        diags.append(dict(dataset=ds,J_minus_B=delta.mean(),lo=np.percentile(boot,2.5),hi=np.percentile(boot,97.5),Gmatched=avg(matched,'end'),**{k:avg(ref,k) for k in ['F','refreshed','G']},near=avg(pro,'near'),uniform=avg(pro,'random'),Ewins=sum(q['E_wins_later'] for q in contrast if q['dataset']==ds and q['run']<5)))
        print({k:round(v,4) for k,v in list(diags[-1].items())[1:]})
        ri=read(f'intervention_{ds}.csv')
        for m in sorted(set(q['view'] for q in ri)):
            a=[v for v in ri if v['view']==m]
            rivals.append(dict(dataset=ds,view=m,**{k:avg(a,k) for k in ['n','crossover','B','other','per_anchor','per_rival','gain','vs_permuted','hindsight_gain']}))
    for name,table in [('summary',summary),('by_stream',byrun),('steps',paths),('decomposition',drops),('contrasts',contrast),('diagnostics',diags),('views',rivals)]:
        save(name+'.csv',table)
    (OUT/'tasks.json').write_text(json.dumps(protocol,indent=1,ensure_ascii=False))
if __name__=='__main__':main(sys.argv[1:] or ['bank','clinc','few'])
