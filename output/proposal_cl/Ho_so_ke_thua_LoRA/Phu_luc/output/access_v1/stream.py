from scoring import *
def run(d,b):
    rows=load(d);x=load_features(d,b);suf='24' if b=='t5' else '6';out=[];detail={}
    for sd in seeds:
        labels,y,tr,te=sets(d,rows,sd);k=len(labels)
        orders=[np.array([labels.index(t) for t in a]) for a in trace_orders] if d=='trace' else [np.random.default_rng(i).permutation(k) for i in seeds]
        for name in (['full','query','only'] if rows[0]['c'] else ['full']):
            f=x[name+suf]
            a=f[tr].reshape(k,-1,f.shape[1]);m,r=summary(a);q=f[te]
            full=maha(m,r,q)
            for no,order in enumerate(orders):
                prev=0;anchor=np.isin(y[te],order[:k//3])
                for end in (k//3,2*k//3,k):
                    key=f'{sd}_{no}_{name}_{end}'
                    ids=order[:end]
                    if end==k:v=full[:,order]
                    else:v=maha(m[order],summary(a[ids])[1],q)
                    pred=ids[v[:,:end].argmax(1)]
                    ok=y[te]==pred;available=np.isin(y[te],ids)
                    aux=dict(old=0,correct_before=0,lost_reorder=0,lost_new=0,regained=0,lost_frozen=0)
                    detail[key]=np.where(available,pred,-1).astype('int16')
                    if prev:
                        old=np.isin(y[te],ids[:prev])
                        before=old&(last==y[te]);reorder=ids[:prev][v[:,:prev].argmax(1)]==y[te]
                        held=ids[previous[:,:end].argmax(1)]==y[te]
                        aux=dict(old=sum(old),correct_before=sum(before),lost_reorder=sum(before&~reorder),
                            lost_new=sum(before&reorder&~ok),regained=sum(old&~before&ok),lost_frozen=sum(before&~held))
                        assert sum(before&~ok)==aux['lost_reorder']+aux['lost_new']
                        detail[key+'_metric_only']=np.where(old,ids[:prev][v[:,:prev].argmax(1)],-1).astype('int16')
                        detail[key+'_bank_only']=np.where(old,ids[previous[:,:end].argmax(1)],-1).astype('int16')
                    out.append(dict(dataset=d,encoder=b,seed=sd,feature=name,order=no,step=end,ids=' '.join(map(str,ids)),
                             n=sum(available),acc=100*ok[available].mean(),anchor_n=sum(anchor),anchor=100*ok[anchor].mean(),**aux))
                    last=pred;previous=v;prev=end
    save(f'{d}_{b}_steps',out)
    np.savez_compressed(H/f'{d}_{b}_steps.npz',**detail)
if __name__=='__main__':
    for b in ['mini','t5']:
        for d in ('trace','quail','sgd','mmlu'):
            while not (W/f'{d}_{b}.npz').exists():time.sleep(2)
            t=time.time();run(d,b);print(b,d,round(time.time()-t,1),flush=True)
