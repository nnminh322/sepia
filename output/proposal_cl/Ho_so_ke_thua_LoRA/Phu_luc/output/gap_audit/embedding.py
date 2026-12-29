"""Single-center shared covariance on mean input embeddings, no encoder pass."""
from design import *
from transformers import AutoTokenizer
from safetensors import safe_open
from scipy.sparse import csr_matrix
from scipy.linalg import solve

def pool(ids,W):
    flat=np.concatenate([np.asarray(x,dtype=np.int32) for x in ids])
    n=np.array(list(map(len,ids)))
    ptr=np.r_[0,n.cumsum()]
    X=csr_matrix((np.ones(len(flat),dtype=np.float32),flat,ptr),shape=(len(ids),len(W)))
    X.sum_duplicates()
    return (X@W)/n[:,None]

def main():
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    with safe_open(TMP/'t5/model.safetensors',framework='np') as f:
        W=f.get_tensor('shared.weight')
    scatter=np.zeros((1024,1024))
    centers=[]
    for t in ORDER:
        d=split(t,'train')
        z=[]
        for chunk in range(0,len(d['Instances']),512):
            texts=[make(t,r,d,'original') for r in d['Instances'][chunk:chunk+512]]
            ids=tok(texts,max_length=512,truncation=True)['input_ids']
            z.append(pool(ids,W))
        x=np.vstack(z)
        centers.append(x.mean(0))
        x-=centers[-1]
        scatter+=x.T@x
    mu=np.stack(centers)
    w=solve(scatter,mu.T,assume_a='pos')
    rows=[r for r in instances() if r[2]!='alignment']
    q=pool([token_ids(tok,r[4]) for r in rows],W)
    pred=(q@w-.5*(mu*w.T).sum(1)).argmax(1)
    save('embedding.csv',[dict(task=t,index=j,prompt=k,embed=ORDER[v]) for (t,j,k,y,s),v in zip(rows,pred)])
if __name__=='__main__':main()
