"""Replay task scoring with causal statistics. No previous evaluation rows used by fitting."""
from design import *
from fit import parameters,discriminant,classify,TBDPENRouter,KMeans
def main():
    verify()
    samples=instances()
    z=np.load(TMP/'emb.npy',allow_pickle=False).astype(float)
    select=[i for i,r in enumerate(samples) if r[0] in OTHER and r[2]!='alignment']
    z=z[select]
    keys=[samples[i][:3] for i in select]
    sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    seen={'maha':[],'multi':[]}
    stages=[]
    for i,t in enumerate(ORDER,1):
        x=train_cache(t).astype(float)
        sig.add_task(t,x)
        labels=KMeans(n_clusters=5,n_init=10,random_state=7).fit_predict(x)
        seen['maha'].append(parameters(x,np.zeros(len(x))))
        seen['multi'].append(parameters(x,labels))
        stages.append({k:classify(z,discriminant(p)) for k,p in seen.items()})
        print('prefix',i,flush=True)
    _,s=sig._copula_scores(z)
    final={(r['task'],int(r['index']),r['prompt']):r for r in read('routes.csv')}
    rows=[]
    for i,preds in enumerate(stages,1):
        preds['sig']=s[:,:i].argmax(1)
        for k,(t,j,condition) in enumerate(keys):
            if ORDER.index(t)>=i:continue
            item=dict(task=t,index=j,prompt=condition,stage=i,added=ORDER[i-1],**{a:ORDER[b[k]] for a,b in preds.items()})
            if i==15:assert all(item[m]==final[(t,j,condition)][m] for m in preds)
            rows.append(item)
    save('history.csv',rows)
if __name__=='__main__':main()
