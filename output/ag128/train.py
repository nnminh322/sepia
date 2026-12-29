"""Same cloned initialization, dropout stream, minibatches and LoRA+ optimizer for A-G."""
from t5mlx import *
import argparse
import gc
ARMS='ABCDEFG'
SEED=7
EPOCHS=2
BATCH=8
def update(p,g,state,step):
    # AdamW with zero weight decay as in the launch configuration.
    norm=mx.sqrt(sum(mx.sum(a*a) for a in g))
    factor=mx.minimum(1.,1./(norm+1e-6))
    q=[]; stats=[]
    for lr,v,grad,(m,s) in zip((.0003,.0024),p,g,state):
        grad=grad*factor
        m=.9*m+.1*grad
        s=.999*s+.001*(grad*grad)
        v=v-lr*(m/(1-.9**step))/(mx.sqrt(s/(1-.999**step))+1e-8)
        q.append(v)
        stats.append((m,s))
    return tuple(q),stats,norm

def load(t):
    o=read_task(t)
    rows=o['rows'][:128]
    meta=json.loads((DIR/f'{t}_kd.json').read_text())
    for r,k in zip(rows,meta['assignments']):
        assert k['index']==r['index'] and r['F']==k['F']
        r.update(k)
        r['C0']=r['C']
        r['coef']['C0']=r['coef']['C']/meta['scale']['C']
    files={u:np.load(WORK/f'{t}-{u}.npy',mmap_mode='r') for u in ['base']+o['options']}
    return rows,files

def loss_parts(logits,y,w,smoothing,teacher=None,coef=None,gate_count=0):
    # All arms average tokens within an example before weighting examples.
    valid=(y!=0)
    lp=logits-mx.logsumexp(logits,axis=-1,keepdims=True)
    gold=-mx.take_along_axis(lp,y[...,None],axis=-1)[...,0]
    def avg(x):return (x*valid).sum(axis=1)/valid.sum(axis=1)
    ce=avg((1.-smoothing)*gold-smoothing*lp.mean(axis=-1))
    sup=(w*ce).sum()/w.sum()
    kd=mx.array(0.)
    if teacher is not None:
        lt=teacher-mx.logsumexp(teacher,axis=-1,keepdims=True)
        kl=(mx.exp(lt)*(lt-lp)).sum(axis=-1)
        kd=(coef*avg(kl)).sum()/max(1,gate_count)
    return sup+kd,sup,kd

def objective(model,arm,rs,idx,files):
    x,y=data(rs,idx)
    w=np.ones(len(idx),dtype=np.float32);eps=0.
    if arm!='A':
        v=np.array([rs[i]['raw'] for i in idx],dtype=np.float32)
        w=np.clip(1+.5*(v/v.mean()-1),.5,3)
        eps=.05*float(np.mean([rs[i]['boundary'] for i in idx]))
    teacher=coef=None
    n=0
    if arm in ('C','D','E','F','G','C0','H'):
        a=np.zeros((*y.shape,32128),dtype=np.float16)
        for j,i in enumerate(idx):
            u=rs[i][arm]
            if u:
                a[j]=files[u][i,:y.shape[1]]
                n+=1
        teacher=mx.array(a).astype(mx.float32)
        coef=mx.array([rs[i]['coef'][arm] for i in idx])
    def step(p):
        z=model.forward(x,y,p,train=True)
        return loss_parts(z,y,mx.array(w),eps,teacher,coef,n)
    return step,x.shape[1]

def train(model,t,arm,rs,files,seed=SEED):
    prefix=f'{t}-{seed}-{arm}'
    path=WORK/(prefix+'.npz')
    log=DIR/(prefix+'.json')
    if log.exists() and path.exists():
        old=json.loads(log.read_text())
        if old['epochs']==EPOCHS and len(old['steps'])==EPOCHS*128//BATCH:return
        raise RuntimeError('Move previous results out of the way first')
    mx.random.seed(seed)
    p=model.init(seed)
    state=[(mx.zeros_like(a),mx.zeros_like(a)) for a in p]
    hist=[]
    start=time.time()
    for ep in range(EPOCHS):
        for idx in chunks(rs,range(128),BATCH,seed*100+ep):
            step=len(hist)+1
            fn,l=objective(model,arm,rs,idx,files)
            # Reset per step so all arms see matched dropout noise.
            mx.random.seed(seed*10000+step)
            (loss,ce,kd),g=mx.value_and_grad(fn)(p)
            p,state,norm=update(p,g,state,step)
            mx.eval(loss,ce,kd,norm,p,state)
            rec=dict(step=step,idx=idx,ce=ce.item(),kd=kd.item(),norm=norm.item(),loss=loss.item(),width=l)
            assert all(math.isfinite(rec[k]) for k in ['loss','ce','kd','norm'])
            hist.append(rec)
            if step in (1,2) or step%8==0:
                print(prefix,step,l,'CE %.4f KD %.4f grad %.3f time %.2f mem %.2f'%(ce.item(),kd.item(),norm.item(),time.time()-start,mx.get_peak_memory()/1e9),flush=True)
    mx.savez(str(path),A=p[0],B=p[1])
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    log.write_text(json.dumps(dict(task=t,seed=seed,arm=arm,batch=BATCH,epochs=EPOCHS,sha256=digest,steps=hist,seconds=time.time()-start),indent=1))
    mx.clear_cache()

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--tasks',nargs='+',default=TASKS)
    args.add_argument('--arms',default=ARMS)
    args.add_argument('--seed',default=SEED,type=int)
    args=args.parse_args()
    model=T5()
    for t in args.tasks:
        rows,files=load(t)
        for arm in (['C0'] if args.arms=='C0' else args.arms):
            train(model,t,arm,rows,files,args.seed)
            gc.collect()
if __name__=='__main__':main()
