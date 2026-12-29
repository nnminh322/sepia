"""Evaluate fixed queries as O4 grows. The model gets only cumulative sufficient statistics."""
import csv, hashlib, os, json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.linalg import solve
from sklearn.covariance import oas

H=Path(__file__).resolve().parent
P=H.parent/'acl_revision/probe'
order=json.loads((H.parent/'o4_direct/design.json').read_text())['order']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (H/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
meta=read(P/'index.csv')
path=Path(os.environ.get('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))/'acl/probe.npz'
with np.load(path) as f:
    assert f['index'].item()==hashlib.sha256((P/'index.csv').read_bytes()).hexdigest()
    X=f['t5'].astype(float)
def key(r):return r['task'],int(r['index']),r['view']
truth={(r['fit'],key(r)):r for r in read(P/'detail.csv') if r['encoder']=='t5' and r['router']=='maha1'}
train={(r['task'],int(r['index']),r['view']):int(r['code']) for r in meta if r['split']=='train'}
pairs={r['task'] for r in meta if r['view']=='B'}
def pick(fit,task):
    ids=[i for t,i,v in train if t==task and v=='full']
    assert len(ids)==128
    if fit=='aug':return X[[train[task,i,v] for i in ids for v in ['full','A' if task in pairs else 'full']]]
    return X[[train[task,i,fit] for i in ids]]
def weights(S,n,mu):
    # Same as sklearn oas(..., assume_centered=True) on within-task residuals.
    c=S/n
    d=c.shape[0]
    m=np.trace(c)/d
    a=(c*c).mean()
    den=(n+1)*(a-m*m/d)
    rho=min((a+m*m)/den,1) if den>0 else 1
    c*=1-rho
    c.flat[::d+1]+=rho*m
    w=solve(c,mu.T,assume_a='pos')
    return w,(mu*w.T).sum(1)*.5
def prefix(fit,views):
    test=[q for q in meta if q['split']=='test' and q['view'] in views]
    query=X[[int(q['code']) for q in test]]
    targets=np.array([order.index(q['task']) for q in test])
    history={}
    S=np.zeros((X.shape[1],X.shape[1]))
    means=[];n=0;perstep=[]
    for j,t in enumerate(order):
        a=pick(fit,t)
        means.append(a.mean(0))
        z=a-means[-1]
        S+=z.T@z
        n+=len(a)
        w,b=weights(S,n,np.array(means))
        score=query@w-b
        pred=score.argmax(1)
        for i,q in enumerate(test):
            if targets[i]>j:continue
            if i not in history:history[i]=[]
            prev=history[i][-1][1] if history[i] else None
            p=order[pred[i]]
            reason=''
            if prev==q['task'] and p!=q['task']:
                reason='new_wins' if p==t else 'old_wins'
            history[i].append((j+1,p,reason))
        for v in views:
            ix=[i for i in history if test[i]['view']==v]
            c=Counter(history[i][-1][2] for i in ix)
            perstep.append(dict(fit=fit,view=v,step=j+1,added=t,n=len(ix),wrong=sum(pred[i]!=targets[i] for i in ix),
                            new_wins=c['new_wins'],old_wins=c['old_wins'],
                            recovered=sum(len(history[i])>1 and history[i][-2][1]!=test[i]['task']==history[i][-1][1] for i in ix)))
    ref,alpha=oas(np.vstack([pick(fit,t)-m for t,m in zip(order,means)]),assume_centered=True)
    np.testing.assert_allclose(ref@w,np.array(means).T,rtol=1e-6,atol=1e-9)
    results=[]
    for i,q in enumerate(test):
        t,idx,v=key(q);h=history[i]
        r=truth[fit,key(q)]
        assert h[-1][1]==r['expert'] and len(h)==len(order)-targets[i]
        results.append(dict(fit=fit,view=v,task=t,index=idx,start=h[0][1],end=h[-1][1],
            start_wrong=int(h[0][1]!=t),end_wrong=int(h[-1][1]!=t),
            lost_id=int(h[0][1]==t!=h[-1][1]),gained_id=int(h[0][1]!=t==h[-1][1]),
            any_interruption=int(h[0][1]==t and any(p!=t for _,p,_ in h)),
            lost_answer_from_correct_id=int(h[0][1]==t)*int(r['lost']),
            fixed_answer_from_correct_id=int(h[0][1]==t)*int(r['fixed']),
            final_lost_vs_assigned=int(r['lost']),final_fixed_vs_assigned=int(r['fixed']),
            sequence=' '.join(p for _,p,_ in h)))
    return results,perstep
def main():
    results=[];perstep=[]
    for fit,vs in [('full',['full','A','B','shared','body']),('aug',['full','B','shared']),('body',['body']),('clean',['clean'])]:
        records,steps=prefix(fit,vs)
        results+=records;perstep+=steps
    save('trajectory.csv',results);save('steps.csv',perstep)
    groups=defaultdict(list)
    for r in results:
        for t in ('all',r['task']):groups[r['fit'],r['view'],t].append(r)
    summary=[]
    for (fit,v,t),rows in groups.items():
        d=dict(fit=fit,view=v,task=t,n=len(rows))
        d.update({k:sum(r[k] for r in rows) for k in list(rows[0])[6:-1]})
        summary.append(d)
    save('summary.csv',summary)
    for v in ['full','body','clean']:
        lengths=defaultdict(Counter)
        for r in meta:
            if r['split']=='test' and r['view']==v:lengths[int(r['tokens'])][r['task']]+=1
        print(v,'length-only oracle',sum(max(counts.values()) for counts in lengths.values()),'of 720')
if __name__=='__main__':main()
