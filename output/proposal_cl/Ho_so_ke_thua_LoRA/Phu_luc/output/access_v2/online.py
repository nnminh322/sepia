"""A router consuming one new intent at a time. No per-example state survives update()."""
import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import normalize

class OnlineRouter:
    def __init__(self,dim,alpha):
        self.alpha=alpha
        self.gram=[np.eye(dim)*alpha for _ in range(2)]
        self.cross=[np.empty((dim,0)) for _ in range(2)]
        self.coef=[None,None]
        self.mean=np.zeros(2*dim)
        self.scatter=np.eye(2*dim)
        self.xy=np.zeros(2*dim)
        self.n=0
        self.rate=0.5

    def update(self,local,window,previous):
        # Inputs are unnormalized role means from one short-window forward.
        local,window,previous=map(normalize,(local,window,previous))
        right=[]
        for j,u in enumerate([local,window]):
            self.gram[j]+=u.T@u
            self.cross[j]=np.column_stack([self.cross[j],u.sum(0)])
            rhs=np.column_stack([self.cross[j],u.T])
            sol=solve(self.gram[j],rhs,assume_a='pos',check_finite=False)
            self.coef[j]=sol[:,:-len(u)]
            h=(u*sol[:,-len(u):].T).sum(1)
            assert np.all(h<1)
            scores=u@self.coef[j]
            # The LOO numerator suffices for the winner, as 1-h is positive.
            scores[:,-1]-=h
            right.append(scores.argmax(1)==scores.shape[1]-1)
        keep=right[0]!=right[1]
        if not keep.any():return
        x=np.hstack([local[keep],previous[keep]])/np.sqrt(2)
        y=right[1][keep].astype(float)
        n=len(y);delta=x.mean(0)-self.mean;shift=y.mean()-self.rate
        z=x-x.mean(0)
        correction=self.n*n/(self.n+n)
        self.scatter+=z.T@z+correction*np.outer(delta,delta)
        self.xy+=z.T@(y-y.mean())+correction*delta*shift
        self.mean+=delta*n/(self.n+n)
        self.rate+=shift*n/(self.n+n)
        self.n+=n

    def predict_scores(self,local,window,previous):
        local,window,previous=map(normalize,(local,window,previous))
        a=local@self.coef[0];c=window@self.coef[1]
        x=np.hstack([local,previous])/np.sqrt(2)
        w=solve(self.scatter,self.xy,assume_a='pos',check_finite=False)
        weight=np.clip((x-self.mean)@w+self.rate,0,1)[:,None]
        return {'online':a*(1-weight)+c*weight,'fixed':(a+c)*.5,
                'rate':a*(1-self.rate)+c*self.rate,'local':a,'window':c}
