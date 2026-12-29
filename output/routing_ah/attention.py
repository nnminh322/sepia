"""Matched E/F/G scalar query. Only G may revisit old training examples."""
import ctypes as ct
from common import *
P=ct.c_void_p;I=ct.c_int
native=ct.CDLL(str(Z/'pool.dylib')).pool
native.argtypes=[P,P,P,I,P,I,P,P,P];native.restype=None
def ptr(x):return None if x is None else x.ctypes.data
class Pool:
    def __init__(self,ds,d):
        self.pos=d['pos'].astype('int64');self.n=d['length'].astype('int64')
        self.h=np.memmap(Z/f'{ds}.bin',dtype='float16',mode='r').reshape(-1,1024)
        assert self.n.max()<=128 and self.n.min()>0 and (self.pos+self.n).max()==len(self.h)
    def apply(self,ix,w,out=None,g=None):
        w=np.ascontiguousarray(w,dtype=np.float32).reshape(-1,1024)
        pos=self.pos[ix];length=self.n[ix]
        if out is None:out=np.empty((len(ix),len(w),1024),'f')
        grad=None
        if g is not None:
            g=np.ascontiguousarray(g,dtype='f');grad=np.zeros_like(w)
            assert g.shape==out.shape
        native(ptr(self.h),ptr(pos),ptr(length),len(ix),ptr(w),len(w),ptr(out),ptr(g),ptr(grad))
        return grad if g is not None else out
    def scale(self,p):
        ss=0.;u=0.;n=0
        for i in p:
            h=self.h[self.pos[i]:self.pos[i]+self.n[i]].astype('f')
            ss=ss+(h*h).sum(0,dtype=float);u=u+h.sum(0,dtype=float);n+=len(h)
        return (1/(32*np.sqrt(np.maximum(ss/n-(u/n)**2,1e-12)))).astype('f')
    def verify(self,p):
        import torch
        torch.set_num_threads(1)
        ids=p[:5];rng=np.random.default_rng(42)
        w=rng.normal(0,.1,(2,1024)).astype('f');q=torch.tensor(w,requires_grad=True)
        out=self.apply(ids,w);g=rng.normal(size=out.shape).astype('f')
        ref=[]
        for i in ids:
            h=torch.tensor(self.h[self.pos[i]:self.pos[i]+self.n[i]].astype('f'))
            ref.append((q@h.T).softmax(1)@h)
        y=torch.stack(ref);(y*torch.tensor(g)).sum().backward()
        np.testing.assert_allclose(out,y.detach().numpy(),rtol=1e-4,atol=1e-5)
        np.testing.assert_allclose(self.apply(ids,w,out,g),q.grad.numpy(),rtol=1e-3,atol=1e-4)
def fit(pool,p,labels,nc,seed,w,scale,steps=48):
    # Train temporary linear classifier and query together. Discard classifier.
    rng=np.random.default_rng(seed)
    W=np.zeros((nc,1024),'f');w=w.copy()
    m=[np.zeros_like(v) for v in (w,W)];v=[np.zeros_like(a) for a in m]
    for k in range(1,steps+1):
        ix=rng.choice(p,32);y=labels[ix]
        q=w*scale
        z=pool.apply(ix,q)
        x=z[:,0];norm=np.linalg.norm(x,axis=1,keepdims=True);u=x/norm
        logits=(16*u)@W.T
        prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        prob[np.arange(len(ix)),y]-=1
        grad=(16/len(ix))*prob
        dx=grad@W;dx=(dx-u*(dx*u).sum(1,keepdims=True))/norm
        dw=pool.apply(ix,q,z,dx[:,None])[0]*scale
        for j,(a,b,lr) in enumerate([(w,dw,.03),(W,grad.T@u,.01)]):
            m[j]=.9*m[j]+.1*b;v[j]=.999*v[j]+.001*b*b
            a-=lr*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)
    return w
def run(ds,runs):
    start=time.time()
    data=dict(np.load(Z/f'{ds}.npz'));x=data.pop('z')[0].astype(float)
    pool=Pool(ds,data)
    for r in runs:
        s=Stream(ds,data,r);s.heads(x);log=Log(s)
        if not r:pool.verify(s.parts[0])
        scale=pool.scale(s.parts[0])
        init=np.stack([np.random.default_rng(sd).standard_normal(1024).astype('f') for sd in SEEDS])
        f=init.copy();stats={m:[Stats() for _ in SEEDS] for m in 'EF'}
        weights=[]
        for j,p in enumerate(s.parts):
            prefix=np.concatenate(s.parts[:j+1])
            local=s.y%s.b
            for t,sd in enumerate(SEEDS):
                f[t]=fit(pool,p,local,s.b,sd+1000*j,f[t],scale)
            if not j:
                e=f.copy();g=f.copy()
                qe=pool.apply(s.i,e*scale)
            else:
                g=np.stack([fit(pool,prefix,s.y,s.b*(j+1),sd+1000*j,init[t],scale) for t,sd in enumerate(SEEDS)])
            weights.append(np.stack([e,f,g])*scale)
            # Old test examples are evaluation only. No fitting on query features.
            qfg=pool.apply(s.i,np.vstack([f,g])*scale)
            now=pool.apply(p,np.vstack([e,f])*scale)
            past=pool.apply(prefix,g*scale)
            for t,sd in enumerate(SEEDS):
                for name,off,q in [('E',0,qe[:,t]),('F',3,qfg[:,t])]:
                    a=stats[name][t];a.update(now[:,off+t].astype(float),local[p],s.b)
                    log.add(name,j,a.score(q.astype(float)),sd)
                a=Stats();a.update(past[:,t].astype(float),s.y[prefix],(j+1)*s.b)
                log.add('G',j,a.score(qfg[:,3+t].astype(float)),sd)
                if not j:assert len(set(row['flat'] for row in log.rows[-3:]))==1
            del past,now,qfg
            if j in [0,s.t-1] or ds=='few':
                print(ds,r,j+1,round(time.time()-start,2),[round(a['end'],2) for a in log.rows[-9:]])
        log.write('att')
        np.savez_compressed(OUT/f'weights_{ds}{r}.npz',queries=np.stack(weights),seeds=SEEDS)
if __name__=='__main__':
    for ds in sys.argv[1:]:run(ds,range(6 if ds=='clinc' else 5))
