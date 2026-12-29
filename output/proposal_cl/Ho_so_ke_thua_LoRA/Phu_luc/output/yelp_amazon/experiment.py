"""Controlled Yelp-only distillation on Amazon, full T5-LoRA train and greedy evaluation."""
from pathlib import Path
import sys,os,hashlib,json,time,csv,math,gc
import numpy as np
HERE=Path(__file__).resolve().parent
AG=HERE.parent/'ag128'
sys.path.insert(0,str(AG))
from train import update, loss_parts
from evaluate import outputs,Tokenizer
from t5mlx import mx,WORK,T5,read_task,chunks,data

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_array(x):return hashlib.sha256(np.array(x).tobytes()).hexdigest()
def write(path,d):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(d,indent=1))
    temp.replace(path)

def train(model,rows,teacher,seed,arm,info,design_id):
    name=f'{seed}-{arm}'
    log=HERE/'logs'/(name+'.json')
    target=HERE/'weights'/(name+'.npz')
    if log.exists() and target.exists():
        rec=json.loads(log.read_text())
        assert rec['sha256']==digest(target) and rec['design']==design_id and len(rec['steps'])==32
        return rec
    weights=np.array(info['weights'],dtype=np.float32)
    p=model.init(seed)
    init_hash=sha_array(p[0])
    state=[(mx.zeros_like(a),mx.zeros_like(a)) for a in p]
    steps=[]
    start=time.monotonic()
    for epoch in range(2):
        for idx in chunks(rows,range(128),8,seed*100+epoch):
            i=len(steps)+1
            x,y=data(rows,idx)
            rr=np.array([rows[k]['raw'] for k in idx],np.float32)
            w=mx.array(np.clip(1+.5*(rr/rr.mean()-1),.5,3))
            eps=.05*float(np.mean([rows[k]['boundary'] for k in idx]))
            active=np.flatnonzero(weights[idx]>0)
            t=None
            if len(active):
                # No student labels or other teacher predictions are used to populate inactive slots.
                mask_logits=np.zeros((8,y.shape[1],32128),dtype=np.float16)
                mask_logits[active]=teacher[np.array(idx)[active],:y.shape[1]]
                t=mx.array(mask_logits).astype(mx.float32)
            coeff=mx.array(weights[idx])
            def loss(params):
                z=model.forward(x,y,params,train=True)
                return loss_parts(z,y,w,eps,t,coeff,8)
            mx.random.seed(seed*10000+i)
            (total,ce,kd),g=mx.value_and_grad(loss)(p)
            p,state,norm=update(p,g,state,i)
            mx.eval(total,ce,kd,norm,p,state)
            r=dict(step=i,idx=idx,active=len(active),weight_sum=float(weights[idx].astype(float).sum()/8),
                   ce=ce.item(),kd=kd.item(),loss=total.item(),grad=norm.item())
            assert all(math.isfinite(r[k]) for k in ('ce','kd','loss','grad'))
            steps.append(r)
            if i in (1,16,32):print('train',name,i,'CE',round(r['ce'],4),'KD',round(r['kd'],5),'s',round(time.monotonic()-start,2),flush=True)
    path=target.with_suffix('.new.npz')
    mx.savez(str(path),A=p[0],B=p[1])
    path.replace(target)
    rec=dict(name=name,seed=seed,arm=arm,design=design_id,init=init_hash,sha256=digest(target),
             duration=time.monotonic()-start,steps=steps)
    write(log,rec)
    return rec

def evaluate(model,rows,tok,rec):
    name=rec['name']
    dest=HERE/'predictions'/(name+'.csv')
    if dest.exists():
        with dest.open() as fp:old=list(csv.DictReader(fp))
        if len(old)==192 and {r['sha256'] for r in old}=={rec['sha256']}:return
    start=time.monotonic()
    params=mx.load(str(HERE/'weights'/(name+'.npz')))
    p=params['A'],params['B']
    labels={r['gold']:r['y'] for r in rows[:128]}
    assert len(labels)==5 and all(labels[r['gold']]==r['y'] for r in rows)
    out=[]
    for idx in chunks(rows,range(128,320),batch=12):
        out.extend(dict(seed=rec['seed'],arm=rec['arm'],sha256=rec['sha256'],**r) for r in outputs(model,p,rows,idx,labels,tok))
    assert len(out)==192 and len({r['group'] for r in out})==192
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(out[0]))
        w.writeheader();w.writerows(sorted(out,key=lambda r:r['index']))
    tmp.replace(dest)
    print('eval',name,'correct',sum(r['em'] for r in out),'NLL',round(np.mean([r['nll'] for r in out]),5),'s',round(time.monotonic()-start,2),flush=True)

def main():
    d=json.loads((HERE/'design.json').read_text())
    tag=digest(HERE/'design.json')
    for f in [WORK/'amazon.json',WORK/'amazon-yelp.npy',AG/'amazon_kd.json',AG/'amazon-7-F.json']:
        assert digest(f)==d['source_hashes'][f.name]
    rows=read_task('amazon')['rows']
    teacher=np.load(WORK/'amazon-yelp.npy',mmap_mode='r',allow_pickle=False)
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    model=T5()
    write(HERE/'weights/modules.json',model.names)
    for s in d['seeds']:
        for arm,info in d['masks'][str(s)].items():
            rec=train(model,rows,teacher,s,arm,info,tag)
            evaluate(model,rows,tok,rec)
            mx.clear_cache()
            gc.collect()
        print('COMPLETE SEED',s,flush=True)
if __name__=='__main__':main()
