"""First-order action of frozen O4 adapters on target training inputs, no source data."""
from pilot import *
from t5mlx import data
class Gate(T5):
    def factors(self,g):
        # j=projection, u=source. d logit / d gate[j,u] evaluated with all gates 0.
        b=(self.right*g[:,:,None,None]).transpose(0,2,1,3).reshape(144,1024,-1)
        return super().factors((self.left,b))
def run():
    model=Gate();tasks=d['order'][:10];rows=datasets['sst2'][:128]
    assert set((r['gold'],tuple(r['y'])) for r in rows)=={('Good',(1804,1)),('Bad',(3862,1))}
    g=mx.zeros((144,len(tasks)));z=[];start=time.time()
    for s in seeds:
        parts=[student(t,s) for t in tasks]
        model.left=mx.concatenate([p[0] for p in parts],axis=1)
        model.right=mx.stack([p[1] for p in parts],axis=1)
        mx.eval(model.left,model.right)
        for metric in ['margin','vocab']:
            deriv=mx.zeros_like(g)
            for ix in chunks(rows,range(128),8):
                x,y=data(rows,ix)
                sign=mx.where(y[:,0]==1804,0.5/71.,-0.5/57.)
                def obj(g):
                    a=model.forward(x,y[:,:1],g)[:,0]
                    if metric=='margin':return (sign*(a[:,1804]-a[:,3862])).sum()
                    return (mx.abs(sign)*((a[:,1804]+a[:,3862])/2-mx.logsumexp(a,axis=-1))).sum()
                value,v=mx.value_and_grad(obj)(g)
                deriv+=v;mx.eval(deriv)
            out=np.array(deriv)
            assert np.isfinite(out).all()
            for i,k in enumerate(model.names):
                if group(k)=='self' and k.endswith('.q'):assert np.max(np.abs(out[i]))<1e-6
                for j,t in enumerate(tasks):
                    z.append(dict(source=t,seed=s,measure=metric,block=group(k),layer=int(k.split('.')[2])+1,proj=k[-1],derivative=float(out[i,j])))
            print(s,metric,round(time.time()-start,2),np.round(out.sum(0),3),flush=True)
    save(P/'gates.csv',z)
if __name__=='__main__':run()
