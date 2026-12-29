"""Retrain matched 128-example pairs on the additional draws. Reuse frozen test representations."""
from shared import *
from extract import WORK,adapter,batch,T5,mx,chunks
from train_heads import train,folds_for,logits
from sweep import runner,outputs,Tokenizer
import gc
HERE=OUT/'draws'

def train_one(rows,src,seed,t,d,tag,model,tok,test):
    key=f'{seed}-{t}'
    dest=HERE/f'predictions/{key}.csv'
    train_x=HERE/f'features/{key}.npz'
    head=HERE/f'heads/{key}.npz'
    if dest.exists():
        assert len(v.csvrows(dest))==len(test) and all(p.exists() for p in (head,train_x,HERE/f'weights/{key}.npz'))
        return
    labels=order_labels(t)
    lookup={r['gold']:r['y'] for r in rows}
    codes={l:lookup[l] for l in labels}
    with np.load(keypath(t,src)) as a:
        assert a['design'].item()==digest(OUT/'design.json')
        test_h=a['h'][128:].astype(float)
        test_z=a['z'][128:].astype(float)
        expected=a['ckpt'].item()
    if not train_x.exists():
        params,weight_id=adapter(model,t,src)
        assert expected==weight_id
        h=np.empty((128,1024),np.float32);z=np.empty((128,len(labels)),np.float32)
        for idx in chunks(rows,range(128),24):
            h[idx],z[idx]=batch(model,params,[rows[k]['ids'] for k in idx],list(codes.values()))
        tmp=train_x.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,design=tag,h=h,z=z,ckpt=weight_id,idx=np.array([r['index'] for r in rows]))
        tmp.replace(train_x)
    with np.load(train_x) as a:
        assert a['design'].item()==tag
        y=np.array([labels.index(r['gold']) for r in rows])
        fold=folds_for(y,seed)
        w,cv,ix,err=train(a['h'].astype(float),a['z'].astype(float),y,fold,d['grid'])
        np.savez_compressed(head,weights=w,cv=cv,choice=ix,folds=fold,err=err,design=tag,input_hash=digest(train_x))
    guesses=logits(test_h,test_z,w).argmax(axis=1)
    rec=runner.train(model,rows,None,seed,t,dict(weights=[0.]*128),tag)
    u=mx.load(str(HERE/f'weights/{key}.npz'))
    out=[]
    index={r['index']:i for i,r in enumerate(test)}
    for idx in chunks(test,range(len(test)),24):
        for obs in outputs(model,(u['A'],u['B']),test,idx,codes,tok):
            g=labels[guesses[index[obs['index']]]]
            out.append(dict(task=t,source=src,seed=seed,design=tag,student=rec['sha256'],head=digest(head),L3=g,**obs))
    assert len(out)==len(test)
    save(f'draws/predictions/{key}.csv',sorted(out,key=lambda r:r['index']))
    mx.clear_cache();gc.collect()
    print('DONE',key,len(out),flush=True)
def main():
    plan=load(HERE/'design.json')
    tag=digest(HERE/'design.json')
    assert plan['parent']==digest(OUT/'design.json') and plan['protocol']==digest(OUT/'draws.md')
    assert digest(WORK/'o4-readout-draws.json')==plan['cache'] and digest(WORK/'o4-direct.json')==v.D['cache']
    rows=load(WORK/'o4-readout-draws.json')
    orig=load(WORK/'o4-direct.json')
    d=load(OUT/'design.json')
    model=T5();runner.HERE=HERE
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    for name,u in plan['samples'].items():
        t=u['task']
        train_one(rows[name],u['source'],u['seed'],t,d,tag,model,tok,orig[t][128:])
    print('ALL DONE',flush=True)
if __name__=='__main__':main()
