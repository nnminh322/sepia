"""Paired source-budget diagnostic using frozen target-side probes, no changes to prior artifacts."""
import numpy as np, os, sys, csv, json
from pathlib import Path
P=Path(__file__).resolve().parent; R=P.parent/'o4_readout'; A=P.parent/'cl_axis'
C=Path(os.environ.get('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))
sys.path.insert(0,str(R))
from train_heads import train,logits,v
from scipy.linalg import eigh
plan=json.loads((R/'design.json').read_text())
tasks=v.ORDER[1:];seeds=[7,27,47]
def records(p):
    with p.open() as h:return list(csv.DictReader(h))
def write(name,rows):
    with (P/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,rows[0].keys());w.writeheader();w.writerows(rows)
def load(p):
    with np.load(p) as z:return dict(z)
def krr(x,y,n):
    # Kernel ridge on centered features and one-hot responses, unpenalized intercept.
    X=x-x[:n].mean(0)
    X/=np.sqrt((X[:n]**2).sum(1).mean())
    Y=np.eye(len(set(y[:n])))[y[:n]]
    G=X[:n]@X[:n].T
    l,u=eigh(G);l=np.maximum(l,0)
    grid=np.logspace(-3,2,11)
    m=Y.mean(0)
    val=[];pred=[]
    for r in grid:
        H=(u*(l/(l+r)))@u.T+1./n
        residual=(Y-H@Y)/(1-H.diagonal()[:,None])
        val.append(np.mean(np.sum(residual**2,axis=1)))
        pred.append((X[128:]@X[:n].T@(u@((u.T@(Y-m))/(l+r)[:,None]))+m).argmax(1))
    return min(val),pred[np.argmin(val)]
def run():
    table=[];raw={}
    baseline={(r['task'],int(r['seed'])):r for r in records(A/'control_selection.csv')}
    for si,seed in enumerate(seeds):
        for t in tasks:
            src=plan['sources'][t]['old7']
            f=C/'acquisition'/f'{t}_{seed}.npz'
            assert f.exists(), f"Run extract_small.py first, missing {f}"
            small=load(f);assert small['sha']==v.check_student(src,seed) and small['source']==src
            a=load(C/'cl_axis'/f'enc_{t}.npz');base=load(R/'features'/f'{t}__base.npz');h=load(R/'heads'/f'{t}__base.npz')
            rows=v.D['tasks'][t]['rows']
            assert all(np.array_equal(q['idx'],[r['index'] for r in rows]) for q in (a,base,small))
            assert v.ORDER.index(src)<v.ORDER.index(t)
            y=np.array([list(h['labels']).index(r['gold']) for r in rows]);k=len(h['labels'])
            assert len(set(y[:32]))==k
            z=np.zeros((len(y),k))
            views={'D':base['h'],'E':a['x'],'S_D':small['d'],'S_E':small['e']}
            folds=h['folds'][si]
            candidates={}
            for name,x in views.items():
                x=x.astype(float)
                w,cv,j,err=train(x[:128],z[:128],y[:128],folds,plan['grid'])
                candidates[name]=(cv[j],logits(x[128:],z[128:],w).argmax(1))
            ref=baseline[t,seed]
            for key,what in [('D','decoder_loss'),('E','encoder_loss')]:
                assert abs(float(ref[what])-candidates[key][0])<1e-6
            if src=='mnli':
                assert abs(float(ref['mnli_loss'])-candidates['S_D'][0])<1e-6
            for key,archive in [('L7',src),('L43',src+'_s43')]:
                u=load(R/'features'/f'{t}__{archive}.npz');l=load(R/'heads'/f'{t}__{archive}.npz')
                assert all(np.array_equal(l[q],h[q]) for q in ('labels','folds')) and np.array_equal(u['idx'],base['idx'])
                candidates[key]=(l['linear_cv'][si].min(),logits(u['h'][128:].astype(float),z[128:],l['linear_weights'][si]).argmax(1))
            for mode,n in [('softmax',128),('ridge',32),('ridge',64),('ridge',128)]:
                f=candidates if mode=='softmax' else {k:krr(x.astype(float),y,n) for k,x in views.items()}
                pred={k:v[1] for k,v in f.items()}
                acc={k:100*np.mean(v==y[128:]) for k,v in pred.items()}
                choices={'base':['D','E'],'src':['S_D','S_E'],'both':['D','E','S_D','S_E']}
                if mode=='softmax':choices.update(old7=['D','E','L7'],old43=['D','E','L43'])
                row=dict(task=t,source_id=src,seed=seed,head=mode,n=n,**{k+'_loss':f[k][0] for k in views})
                choices['with_source_D']=['D','E','S_D']
                for key,options in choices.items():
                    chosen=min(options,key=lambda k:f[k][0])
                    row[key+'_pick']=chosen;pred[key]=pred[chosen]
                    acc[key]=acc[chosen];acc[key+'_oracle']=max(acc[v] for v in options)
                raw[f'{seed}_{t}_{mode}{n}']=np.stack([pred[m]==y[128:] for m in ('base','src','both')])
                metrics=['with_source_D','D','E','S_D','S_E','base','src','both','base_oracle','both_oracle','L7','L43','old7','old43']
                table.append({**row,'old7_pick':row.get('old7_pick',''),'old43_pick':row.get('old43_pick',''),**{k:acc.get(k,'') for k in metrics}})
            print(seed,t,src,round(acc['base'],2),round(acc['both'],2),flush=True)
        write('results',table);np.savez_compressed(P/'correct.npz',**raw)
if __name__=='__main__':run()
