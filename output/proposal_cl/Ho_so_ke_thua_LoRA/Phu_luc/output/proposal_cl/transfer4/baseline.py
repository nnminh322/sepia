"""Use the same 128-shot source weights for the direct and head baselines. No source selection on test."""
from engine import *
from sklearn.covariance import oas
from scipy.linalg import solve
def encode(m,rows):
    z=np.empty((len(rows),1024),'f')
    for ix in chunks(rows,range(len(rows)),24):
        ids,_=data(rows,ix)
        h=m.encode(ids,{})[0].astype(mx.float32)
        mask=(ids!=0).astype(mx.float32)[:,:,None]
        z[ix]=np.array((h*mask).sum(1)/mask.sum(1))
    return z
def prior(m,t):
    if t=='mnli':return encode(m,datasets[t][:128])
    with np.load(WORK/'cl_axis'/f'enc_{t}.npz') as a:
        assert a['src']==digest(O/'cl_axis/encoder.py')
        assert list(a['idx'])==[r['index'] for r in datasets[t]]
        return a['x']
def routing(m):
    if (P/'routes.csv').exists():return
    prev=[];rec=[];wrong=set()
    for j,t in enumerate(d['order'][:10]):
        x=prior(m,t)
        if t in SRC:
            test=x[128:].astype(float)
            for draw in DRAWS:
                inp=encode(m,trainset[t][draw]).astype(float)
                for n in N:
                    tr=prev+[inp[:n]]
                    mu=np.stack([v.mean(0) for v in tr])
                    a=np.concatenate([v-u for v,u in zip(tr,mu)])
                    mat=oas(a,assume_centered=True)[0]
                    w=solve(mat,mu.T,assume_a='pos')
                    pred=(test@w-.5*(mu*w.T).sum(1)).argmax(1)
                    for q,k in zip(datasets[t][128:],pred):
                        label=d['order'][k]
                        rec.append(dict(t=t,draw=draw,n=n,index=q['index'],pred=label))
                        if label!=t:wrong.add((t,label))
        prev.append(x[:128].astype(float))
    for t,u in sorted(wrong):
        ids={r['index'] for r in rec if r['t']==t and r['pred']==u}
        for s in SEEDS:
            a=evaluate(m,student(u,s),t,[r for r in datasets[t][128:] if r['index'] in ids])
            atomic_npz(P/'pred'/f'wrong-{t}-{s}-{u}.npz',**a)
    save(P/'routes.csv',rec)
    print('routing',sum(q['pred']!=q['t'] for q in rec),len(rec),wrong)
def main():
    m=T5();(P/'pred').mkdir(exist_ok=True)
    start=time.time()
    for t in SRC:
        for s in SEEDS:
            for a in ['related','shuffle','other']:
                path=P/'pred'/f'direct-{t}-{s}-{a}.npz'
                if path.exists():continue
                p=source(t,s,a)
                test=evaluate(m,p,t,datasets[t][128:],a=='related')
                if a=='related':
                    for draw in DRAWS:
                        z=evaluate(m,p,t,trainset[t][draw],True)
                        atomic_npz(Z/f'features-{t}-{s}-{draw}.npz',**z)
                    np.save(Z/f'testh-{t}-{s}.npy',test.pop('h'))
                atomic_npz(path,**test)
                print('DIRECT',t,s,a,round(time.time()-start,1))
                mx.clear_cache()
    routing(m)
if __name__=='__main__':main()
