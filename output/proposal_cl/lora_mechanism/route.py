"""One training centroid per task, pooled OAS, one common decision for all arms."""
from pilot import *
from scipy.linalg import solve
from sklearn.covariance import oas
def vectors(t):
    rows=datasets[t]
    if t!='mnli':
        with np.load(WORK/'cl_axis'/f'enc_{t}.npz') as a:
            assert a['src']==digest(O/'cl_axis/encoder.py')
            assert list(a['idx'])==[r['index'] for r in rows]
            return a['x'].astype(float)
    model=T5();x=np.zeros((128,1024))
    for ix in chunks(rows,range(128),24):
        ids,_=ex.data(rows,ix)
        h=model.encode(ids,{})[0].astype(mx.float32)
        mask=(ids!=0).astype(mx.float32)[:,:,None]
        x[ix]=np.array((h*mask).sum(1)/mask.sum(1))
    return x
def main():
    X=[];means=[];out=[]
    for j,t in enumerate(d['order']):
        x=vectors(t);m=x[:128].mean(0);X.append(x[:128]-m);means.append(m)
        if t=='sst2':test=x[128:]
        if j>=d['order'].index('sst2'):
            c=oas(np.concatenate(X),assume_centered=True)[0]
            mu=np.stack(means);W=solve(c,mu.T,assume_a='pos')
            pred=(test@W-.5*(W.T*mu).sum(1)).argmax(1)
            for r,k in zip(datasets['sst2'][128:],pred):out.append(dict(stage=j+1,index=r['index'],pred=d['order'][k]))
            print(j+1,np.unique(pred,return_counts=True))
    save(P/'routes.csv',out)
if __name__=='__main__':main()
