from scoring import *
from matched import run
import matched,torch
from transformers import AutoModel
from features import batches
torch.set_num_threads(3)
device='mps' if torch.backends.mps.is_available() else 'cpu'
def encode(d,model):
    rows=load(d);items=[]
    for r in rows:
        l=r['qb'];t=r['b'];assert not r['bcut']
        items.append([101]+t[l+1:-1]+t[1:1+l]+[102])
    cache={k:np.empty((len(rows),384)) for k in ['full6','query6','prefix6','random6']}
    rng=np.random.default_rng(913)
    with torch.inference_mode():
        for ix,t in batches(items,4096):
            a=torch.tensor(t,device=device)
            z=model(input_ids=a,attention_mask=(a!=0).long()).last_hidden_state.cpu().numpy().astype(float)
            for i,j in enumerate(ix):
                n=len(items[j]);l=rows[j]['qb']
                cache['full6'][j]=z[i,:n].mean(0)
                cache['query6'][j]=z[i,n-l-1:n-1].mean(0)
                cache['prefix6'][j]=z[i,1:min(n-l-1,l+1)].mean(0)
                cache['random6'][j]=z[i,rng.choice(np.arange(1,n-1),size=l,replace=False)].mean(0)
    return cache
def main():
    model=AutoModel.from_pretrained(W/'mini',local_files_only=True).eval().to(device)
    out=[]
    for d in ['quail','sgd']:
        x=encode(d,model)
        rows=load(d);pred=[]
        for s in seeds:
            labels,y,tr,te=sets(d,rows,s)
            guess={}
            for v,z in x.items():
                p=classic(z,tr,te,y,len(labels),False)['maha'].argmax(1)
                guess[v]=p
                out.append(dict(dataset=d,seed=s,view=v,n=len(te),correct=sum(p==y[te]),acc=100*np.mean(p==y[te])))
            for j,i in enumerate(te):pred.append(dict(seed=s,row=i,gold=y[i],**{v:p[j] for v,p in guess.items()}))
        save(d+'_reverse_pred',pred)
        if d=='sgd':
            x['only6']=load_features('sgd','mini')['only6']
            matched.load_features=lambda d,b:x
            run('reverse')
    save('position',out)
if __name__=='__main__':main()
