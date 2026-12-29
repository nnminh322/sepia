import numpy as np
sm=lambda v: np.exp(v-v.max())/np.exp(v-v.max()).sum()
att=lambda H,w: sm(H@w)@H
HA=np.array([[1.,0],[0,1]]); HB=np.array([[0.,1],[1,0]]); rng=np.random.default_rng(0)
print('phan vi du goc: lech lon nhat giua attention pooling cua H_A va H_B qua 10000 w ngau nhien:',max(np.abs(att(HA,w)-att(HB,w)).max() for w in rng.normal(size=(10000,2))*3))
HC=np.array([[1.,0],[-1,0]]); HD=np.array([[0.,1],[0,-1]]); w=np.array([1.,0])
print('vi du thay the: mean',HC.mean(0),HD.mean(0),'attention',att(HC,w),att(HD,w))
# vi du muc 4: chieu 0 = task, chieu 1 = mien. Mahalanobis covariance chung, hai kieu du lieu train
def run(dec,n=2000):
    r=np.random.default_rng(1); s=.05
    a=r.integers(0,2,n); c=r.integers(0,2,n) if dec else a.copy()
    X=np.c_[np.where(a==0,.1,-.1),np.where(c==0,.9,-.9)]+r.normal(size=(n,2))*s
    m=np.array([X[a==k].mean(0) for k in (0,1)]); S=np.cov((X-m[a]).T); W=np.linalg.solve(S,(m[0]-m[1])); b=-.5*W@(m[0]+m[1])
    T={'A (sentiment, food)':([.1,.9],0),'B (topic, food)':([-.1,.9],1),'C (sentiment, laptop)':([.1,-.9],0),'D (topic, laptop)':([-.1,-.9],1)}
    print('train','ghep cheo' if dec else 'moi task mot mien','| huong Mahalanobis (task, mien)',np.round(W/np.abs(W).max(),3),{k:('dung' if (np.dot(W,v)+b>0)==(y==0) else 'SAI') for k,(v,y) in T.items()})
run(False); run(True)
