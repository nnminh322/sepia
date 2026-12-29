from score import *
sys.path.insert(0,str(ROOT))
import torch
from src.sigroute.router.router import TBDPENRouter
torch.set_num_threads(1)
class ScoresOnly(TBDPENRouter):
    # Copula scores read immutable statistics only. Skip the unused inter-task graph.
    def _rebuild_graph(self):pass
def sig(n):
    t=time.time()
    rows,x=data(n)
    res=[];labs=[];pred=[]
    for fit in (['native','body'] if n=='super' else ['seen'] if n in ('mams','wnut') else ['native']):
        labels,y,tr,te=indices(rows,fit)
        model=ScoresOnly(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
        for j,lab in enumerate(labels):model.add_task(lab,x['all24'][tr[y[tr]==j]])
        scores=[]
        for j in range(0,len(te),96):
            _,s=model._copula_scores(x['all24'][te[j:j+96]])
            scores.append(s)
            if j%480==0:print(n,fit,j,round(time.time()-t,1),flush=True)
        out,li,p=pack(n,rows,labels,y,tr,te,fit,[('all24','sig',np.concatenate(scores))])
        res+=out;labs+=li;pred+=p
    for k,q in [('sig',res),('sig_labels',labs),('sig_pred',pred)]:save(n+'_'+k,q)
    print('finished',n,time.time()-t,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or ['super','bank','clinc','mams','wnut']:sig(n)
