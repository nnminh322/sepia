"""Is the entrant calibration target adequately supported by the old pool?"""
from core import *
def run(b):
    f=features_v3(b);stats=[]
    coef={(int(r['seed']),int(r['order']),float(r['alpha']),int(r['step'])):r for r in fetch(b+'_history')}
    for sd in seeds:
        with np.load(O/f'{b}_{sd}.npz') as z:P=dict(zip(z['keys'],z['preds']))
        for alpha in [1.,.1]:
            for order in seeds:
                ids,tr,extra=layout(sd,order)
                for k,z in enumerate(zip(*[ridge_steps(f[v],tr,extra,alpha) for v in 'ac']),1):
                    if k<9:continue
                    t,e,_,_=map(tuple,zip(*z))
                    r=coef[sd,order,alpha,k]
                    w,v=float(r['single_w']),float(r['single_bias'])
                    row=dict(model=b,alpha=alpha,seed=sd,order=order,step=k)
                    for name,s,y0 in [('sup',t,np.arange(k*46)//46),('test',e,np.argsort(ids)[gold])]:
                        A=(s[0]+s[1])/2;B=A.copy()
                        B[:,-1]=s[0][:,-1]*(1-w)+s[1][:,-1]*w+v
                        if name=='test':assert np.array_equal(predict(B,ids),P[f'{alpha}_{order}_{k}_single'])
                        x=A.argmax(1)==y0;y1=B.argmax(1)==y0
                        base=A[:,:-1].argmax(1)==y0
                        old=y0<k-1;new=y0==k-1
                        delta=y1.astype(float)-x
                        row[name+'_risk']=np.sum(base&~x)
                        row[name+'_adjusted_risk']=np.sum(base&~y1)
                        row[name+'_old']=delta[old].sum()
                        row[name+'_new']=delta[new].sum()
                        row[name+'_pp']=100*delta[y0<k].mean()
                        if name=='sup':assert row[name+'_pp']>=-1e-9
                    stats.append(row)
        print(b,sd,flush=True)
    write(b+'_risk',stats)
if __name__=='__main__':
    for b in sys.argv[1:] or ['t5','mini']:run(b)
