"""Validate checkpoints and compare the matched examples under changes to 96 training rows."""
from shared import *
from train_heads import folds_for,nll,logits
from evaluate_heads import DATA,EPS,ratio
from scipy.special import softmax
from collections import defaultdict
H=OUT/'draws'
def vector(a):
    return np.array([float(a[k]) for k in ['L1','L2','L3','L4','L4_greedy']])
def metrics(q):
    a,b,c,d,e=q
    return dict(L1=a,L2=b,L3=c,L4=d,L4_greedy=e,gain=c-b,remaining=d-c,
                gap_before=d-b,closed_pct=ratio(c-b,d-b))
def overview(condition,arr):
    # rows = tasks, columns = L1 through L4 and greedy LoRA.
    a,b,c,d,e=arr.T
    gap=d-b
    sel=gap>EPS
    return dict(condition=condition,n_tasks=len(arr),**metrics(arr.mean(axis=0)),n_positive=int(sel.sum()),
                pos_gap=gap[sel].mean(),pos_gain=(c-b)[sel].mean(),pos_closed=ratio((c-b)[sel].mean(),gap[sel].mean()),
                capped_positive_closed=ratio(np.minimum(c-b,gap)[sel].sum(),gap[sel].sum()),
                n_at_least_lora=int((c-d>=-EPS).sum()),n_within2=int((c-d>=-2-EPS).sum()),
                n_gain=int((c-b>EPS).sum()))
def verify_one(t,name,entry,tag):
    seed=entry['seed'];src=entry['source']
    assert src==views(DATA,t).get('old7','base')
    assert name==str(seed)+'-'+t
    orig=v.D['tasks'][t]['rows']
    tr=entry['rows']
    for k in ('index','token_hash','group','prompt_hash','gold','y'):
        assert [r[k] for r in tr[:32]]==[r[k] for r in orig[:32]]
    for k in ('token_hash','group'):
        assert len({r[k] for r in tr+orig[128:]})==len(orig)
    assert len({r['index'] for r in tr})==128 and len(set(r['index'] for r in orig[:128])&set(r['index'] for r in tr))==entry['original_overlap']
    log=load(H/f'logs/{name}.json')
    assert log['seed']==seed and log['arm']==t and log['design']==tag
    assert log['sha256']==digest(H/f'weights/{name}.npz') and len(log['steps'])==32
    assert all(step['loss']==step['ce'] and step['kd']==0 for step in log['steps'])
    for ep in (0,1):
        assert sorted(i for step in log['steps'][ep*16:ep*16+16] for i in step['idx'])==list(range(128))
    labels=order_labels(t)
    hf=H/f'heads/{name}.npz';xf=H/f'features/{name}.npz'
    with np.load(hf) as model,np.load(xf) as x,np.load(keypath(t,src)) as test:
        assert model['input_hash'].item()==digest(xf)
        assert x['design'].item()==model['design'].item()==tag
        assert x['ckpt'].item()==test['ckpt'].item() and list(x['idx'])==[r['index'] for r in tr]
        y=np.array([labels.index(r['gold']) for r in tr])
        np.testing.assert_array_equal(model['folds'],folds_for(y,seed))
        cv=model['cv']
        assert np.isclose(cv[0],nll(x['z'].astype(float),y).mean())
        assert cv.argmin()==model['choice'].item() and model['err'].item()<2e-6
        w=model['weights']
        lam=DATA['grid'][cv.argmin()]
        if lam is None:assert np.count_nonzero(w)==0
        else:
            raw=x['h'].astype(float)
            mean=raw.mean(axis=0);scale=np.linalg.norm(raw-mean)/np.sqrt(128)
            w0=np.vstack([w[:-1]*scale,w[-1]+mean@w[:-1]])
            feat=np.column_stack(((raw-mean)/scale,np.ones(128)))
            p=softmax(logits(raw,x['z'].astype(float),w),axis=1);p[np.arange(128),y]-=1
            assert abs(feat.T@p/128+lam*w0).max()<4e-6
        g=logits(test['h'][128:].astype(float),test['z'][128:].astype(float),w).argmax(axis=1)
    rows=v.csvrows(H/f'predictions/{name}.csv')
    by_id={int(r['index']):r for r in rows}
    assert len(by_id)==len(rows)==len(orig)-128
    old=refrows(DATA,t,src)
    obs=[];hh=digest(hf)
    for r,z,k in zip(orig[128:],old,g):
        a=by_id[r['index']]
        assert a['group']==r['group'] and a['gold']==r['gold'] and a['task']==t and a['source']==src
        assert a['student']==log['sha256'] and a['head']==hh and a['design']==tag
        assert a['L3']==labels[k] and a['forced'] in labels
        obs.append([int(z['em']),int(z['forced_em']),int(a['L3']==r['gold']),int(a['forced']==r['gold']),int(v.norm(a['pred'])==v.norm(r['gold']))])
    return np.mean(obs,axis=0)*100

def main():
    partial='--partial' in sys.argv
    d=load(H/'design.json')
    assert d['protocol']==digest(OUT/'draws.md') and d['parent']==digest(OUT/'design.json')
    tag=digest(H/'design.json')
    original={(a['task'],int(a['seed'])):vector(a) for a in v.csvrows(OUT/'by_seed.csv')
              if a['selector']=='old7' or a['task']=='mnli'}
    per=[];results=defaultdict(dict)
    for name,entry in d['samples'].items():
        if partial and not (H/f'predictions/{name}.csv').exists():continue
        t,s=entry['task'],entry['seed']
        a=verify_one(t,name,entry,tag)
        results[t][s]=a
        np.testing.assert_allclose(a[:2],original[t,s][:2])
        per.append(dict(task=t,seed=s,source=entry['source'],overlap=entry['original_overlap'],**metrics(a)))
    print('Verified',len(per),'additional student and readout pairs')
    if partial:
        for r in per[-4:]:print(r['task'],r['seed'],round(r['L3'],2),round(r['L4'],2))
        return
    assert len(per)==30 and all(set(a)=={27,47} for a in results.values())
    save('draws/per_run.csv',per)
    comp=[];mat=defaultdict(list)
    for t in v.ORDER:
        a=original[t,7];b=results[t][27];c=results[t][47]
        sets={'fixed_128':np.mean([original[t,s] for s in v.SEEDS],axis=0),
              'original_7':a,'draw_27':b,'draw_47':c,'two_new':(b+c)/2,'three_draws':(a+b+c)/3}
        for key,value in sets.items():
            comp.append(dict(task=t,condition=key,**metrics(value)))
            if t!='mnli':mat[key].append(value)
    save('draws/by_task.csv',comp)
    summary=[overview(key,np.array(data)) for key,data in mat.items()]
    save('draws/summary.csv',summary)
    for r in summary:print(r['condition'],[round(r[k],3) for k in ('L2','L3','L4','pos_closed','capped_positive_closed')])
if __name__=='__main__':main()
