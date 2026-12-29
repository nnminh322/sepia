"""Readout baseline check. Run after encoder.py and assess.py."""
from assess import ROOT,R,S,C,write,read_csv,np,tasks,seeds,defaultdict
def main():
    data=defaultdict(list)
    for q in read_csv(S/'predictions.csv'):
        data[q['task'],int(q['seed'])].append(q)
    enc={(q['task'],int(q['seed'])):q for q in read_csv(ROOT/'encoder.csv')}
    rows=[]
    N=20000
    rng=np.random.default_rng(713420)
    weights=rng.multinomial(3,[1/3]*3,size=N)/3
    resampled=[]
    routes=[]
    methods=['decoder','encoder','mnli','base_cv','cv','plus_cv','fresh']
    for t in tasks:
        paired=[]
        with np.load(R/'heads'/f'{t}__base.npz') as h:
            for i,s in enumerate(seeds):
                with np.load(S/f'seed{s}/{t}.npz') as f,np.load(C/f'enc_{t}_{s}.npz') as a:
                    nll=[h['linear_cv'][i].min(),a['cv'].min(),f['linear_loss'].min()]
                    assert nll[1]==float(enc[t,s]['linear_cv'])
                    without=int(np.argmin(nll[:2]))
                    original=2*int(nll[2]<nll[0])
                    plus=int(np.argmin(nll))
                    routes.append(dict(task=t,seed=s,**{methods[i]+'_loss':z for i,z in enumerate(nll)},
                                       without=methods[without],two=methods[original],plus=methods[plus]))
                    def acc(k):return np.array([q[k]==q['gold'] for q in data[t,s]])
                    candidates=np.stack([acc('base_linear'),a['correct'],acc('linear'),acc('lora')],axis=0)
                    assert np.isclose(candidates[1].mean()*100,float(enc[t,s]['em']))
                    paired.append(candidates[[0,1,2,without,original,plus,3]]*100.)
        z=np.stack(paired)
        rows.append(dict(task=t,**dict(zip(methods,z.mean((0,2)))),added=(z[:,5]-z[:,3]).mean()))
        n=z.shape[2]
        counts=rng.multinomial(n,np.full(n,1/n),size=N)/n
        resampled.append(np.einsum('bs,bsk->bk',weights,(counts@z.reshape(-1,n).T).reshape(N,len(seeds),len(methods))))
    write('control_selection',routes)
    write('control_tasks',rows)
    samples=np.mean(resampled,0)
    lines=[]
    for i,name in enumerate(methods):
        result=dict(method=name,em=np.mean([r[name] for r in rows]))
        for ref in ('base_cv','cv','fresh'):
            diff=np.array([r[name]-r[ref] for r in rows])
            result['vs_'+ref]=diff.mean()
            result['lo_'+ref],result['hi_'+ref]=np.percentile(samples[:,i]-samples[:,methods.index(ref)],[2.5,97.5])
        lines.append(result)
        print(name,*[round(v,3) for v in list(result.values())[1:]])
    write('control',lines)
    print('choices',[(key,sum(r['plus']==key for r in routes)) for key in methods[:3]])
    p=[q for q in read_csv(ROOT/'policies.csv') if q['head']=='linear' and q['rule']=='cv'][0]
    assert np.isclose(float(p['em']),lines[4]['em']) and np.isclose(float(p['low_fresh']),lines[4]['lo_fresh'])
if __name__=='__main__':main()
