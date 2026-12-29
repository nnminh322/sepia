"""Post-hoc controls. Avoid refitting covariance to test rows."""
from audit import *
def yahoo():
    parts=[pick('full',t) for t in order]
    means=np.array([a.mean(0) for a in parts])
    rows=[r for r in meta if r['split']=='test' and r['view']=='B']
    qs=X[[int(r['code']) for r in rows]]
    wts={}
    for n in (14,15):
        scatter=np.zeros((X.shape[1],X.shape[1]))
        for a,m in zip(parts[:n],means[:n]):
            scatter+=(a-m).T@(a-m)
        w,b=weights(scatter,n*128,means)
        wts[n]=qs@w-b
    history={ (q['task'],int(q['index'])):q for q in read(H/'trajectory.csv') if q['fit']=='full' and q['view']=='B'}
    out=[]
    for i,r in enumerate(rows):
        t,idx,v=key(r)
        h=history[t,idx]
        d=dict(task=t,index=idx)
        for n in (14,15):
            for k in (14,15):d[f'cov{n}_bank{k}']=order[wts[n][i,:k].argmax()]
        assert h['sequence'].split()[-2:]==[d['cov14_bank14'],d['cov15_bank15']]
        d['lost_answer_at_end_vs_assigned']=h['final_lost_vs_assigned']
        out.append(d)
    save('yahoo.csv',out)
    for k in list(out[0])[2:-1]:
        print(k,'errors',sum(r[k]!=r['task'] for r in out),'to yahoo',sum(r[k]=='yahoo' for r in out))
    print('changes',sum(r['cov14_bank14']!=r['cov15_bank15'] for r in out))
def simple():
    out=[]
    for fit,views in [('full',['full','A','B','shared']),('aug',['full','B','shared'])]:
        parts=[pick(fit,t) for t in order]
        means=np.array([a.mean(0) for a in parts])
        for v in views:
            rows=[r for r in meta if r['split']=='test' and r['view']==v]
            qs=X[[int(r['code']) for r in rows]]
            scores={'euclidean':qs@means.T-.5*(means*means).sum(1),'cosine':(qs@means.T)/np.linalg.norm(means,axis=1)}
            for rule,s in scores.items():
                rank=s.argmax(1)
                out.append(dict(fit=fit,view=v,method=rule,n=len(rows),miss=sum(order[j]!=r['task'] for j,r in zip(rank,rows))))
    save('simple.csv',out)
if __name__=='__main__': yahoo();simple()
