"""A deterministic sanity check on a readout symmetry. No new LM forward."""
import sys
from assess import R,plan,np,gram,sim
sys.path.insert(0,str(R))
from train_heads import train,logits

def check():
    a=np.load(R/'features/amazon__base.npz')
    h=np.load(R/'heads/amazon__base.npz')
    x=a['h'].astype(float)
    y=np.array([list(a['labels']).index(r['gold']) for r in plan['tasks']['amazon']['rows'][:128]])
    z=np.zeros_like(a['z'],dtype=float)
    rng=np.random.default_rng(0)
    k=x.shape[1]
    transformed=3*x[:,rng.permutation(k)]*rng.choice([-1,1],size=k)+rng.normal(size=k)*3
    def predict(u):
        w,cv,j,_=train(u[:128],z[:128],y,h['folds'][0],[None,1.,.1,.01,.001,.0001,.00001])
        return logits(u[128:],z[128:],w),cv,j
    p,l,j=predict(x)
    q,m,i=predict(transformed)
    assert j==i and np.array_equal(p.argmax(1),q.argmax(1))
    np.testing.assert_allclose(l,h['linear_cv'][0],atol=2e-5)
    np.testing.assert_allclose(m,l,atol=2e-5)
    print('Amazon, seed 7. Centroid shift:',np.linalg.norm(x[:128].mean(0)-transformed[:128].mean(0)))
    print('Centered similarity:',sim(gram(x[:128]),gram(transformed[:128])))
    print('Max CV NLL deviation:',np.max(abs(l-m)))
    print('Equal predictions:',sum(p.argmax(1)==q.argmax(1)),'/',len(p))
if __name__=='__main__':check()
