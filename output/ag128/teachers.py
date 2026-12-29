"""Cache teacher logits for 128 training inputs. Calibrate E within this budget."""
from t5mlx import *
def main(t,model):
    obj=read_task(t)
    rows=obj['rows'][:128]
    start=time.time()
    caps={}
    length=max(len(r['y']) for r in rows)
    for name in ['base']+obj['options']:
        p=model.old(name)
        path=WORK/f'{t}-{name}.npy'
        if not path.exists():
            logits=np.zeros((128,length,32128),dtype=np.float16)
            for idx in chunks(rows,range(128),batch=8):
                x,y=data(rows,idx)
                z=model.forward(x,y,p)
                logits[idx,:y.shape[1]]=np.array(z.astype(mx.float16))
            assert np.isfinite(logits).all()
            np.save(path,logits)
        a=mx.array(np.load(path)).astype(mx.float32)
        _,y=data(rows,range(128))
        lp=mx.take_along_axis(a,y[...,None],axis=-1)[...,0]-mx.logsumexp(a,axis=-1)
        caps[name]=np.array(mx.exp(mx.sum(lp*(y!=0),axis=1)/mx.sum(y!=0,axis=1)))
        print(t,name,len(caps[name]),np.mean(caps[name]),round(time.time()-start,2),flush=True)
    cal={u:float(caps[u][obj['cal']].mean()) for u in obj['options']}
    fixed=max(cal,key=cal.get)
    for r in rows:
        r['C']='base' if r['F'] else ''
        r['E']=fixed if r['F'] else ''
    w={}
    for arm in 'CDEFG':
        w[arm]=np.array([.5*r['prox']*caps[r[arm]][i] if r[arm] else 0. for i,r in enumerate(rows)],dtype=float)
        assert w[arm].sum()>0
    scale={k:float(w['F'].sum()/v.sum()) for k,v in w.items()}
    for i,r in enumerate(rows):
        r['coef']={k:float(v[i]*scale[k]) for k,v in w.items()}
        r['kappa']={name:float(a[i]) for name,a in caps.items()}
    info=dict(cal=cal,teacher=fixed,raw_mean={k:float(v.mean()) for k,v in w.items()},scale=scale,
              assignments=[{k:r[k] for k in ['index','C','D','E','F','G','coef','kappa']} for r in rows])
    (DIR/f'{t}_kd.json').write_text(json.dumps(info,indent=1))
    print(t,'Fixed',fixed,'raw_mean',info['raw_mean'],'scale',scale,flush=True)
if __name__=='__main__':
    model=T5()
    for t in TASKS:main(t,model)
