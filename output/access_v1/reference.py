from scoring import *
sys.path.insert(0,str(H.parents[1]))
import torch
from src.sigroute.router.router import TBDPENRouter
torch.set_num_threads(1)
class Static(TBDPENRouter):
    def _rebuild_graph(self):pass
def run(d):
    x=load_features(d,'t5')['full24']
    labels,y,tr,te=sets(d,load(d),7)
    model=Static(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    for j,t in enumerate(labels):model.add_task(t,x[tr[y[tr]==j]])
    assert model._expert_ids==labels
    out=[]
    for jj in range(0,len(te),128):
        ix=te[jj:jj+128];r,s=model._copula_scores(x[ix])
        assert np.isfinite(s).all()
        out.extend(dict(seed=7,row=i,gold=y[i],sig24=z,diagonal24=a) for i,z,a in zip(ix,s.argmax(1),r.argmax(1)))
    print(d,len(out),100*np.mean([q['gold']==q['sig24'] for q in out]),flush=True)
    save(d+'_sig',out)
if __name__=='__main__':
    for d in ('trace','quail','sgd','mmlu'):
        while not (W/f'{d}_t5.npz').exists():time.sleep(2)
        run(d)
