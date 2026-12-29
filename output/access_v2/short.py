from features import *
from prep import ids,T,B
def run(b):
    modelkey='t' if b=='t5' else 'b'
    d=load('sgd')
    if b=='t5':
        sys.path.insert(0,str(H.parent/'id_ext'))
        from encode import layers,T5,mx
        model=T5()
    else:
        import torch
        from transformers import AutoModel
        torch.set_num_threads(4)
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=AutoModel.from_pretrained(W/'mini',local_files_only=True).eval().to(device)
    mem={}
    items=[r[modelkey][:int(b=='mini')+r['q'+modelkey]]+ids(T if b=='t5' else B,r['c'][r['c'].rindex('USER:'):])+[r[modelkey][-1]] for r in d]
    for ix,a in batches(items,3072):
        pos=np.arange(a.shape[1])[None,:]
        q0=int(b=='mini');p0=np.array([d[i]['q'+modelkey] for i in ix])[:,None]+q0
        end=(a!=0).sum(1)[:,None]-1
        masks=[(pos>=q0)&(pos<p0),(pos>=p0)&(pos<end),a!=0]
        w=np.stack([v/v.sum(1,keepdims=True) for v in masks],1).astype(np.float32)
        if b=='t5':
            z,_=model.encode(mx.array(a),{})
            pooled=np.array(mx.array(w)@z.astype(mx.float32))
        else:
            with torch.inference_mode():
                tok=torch.tensor(a,dtype=torch.long,device=device)
                z=model(input_ids=tok,attention_mask=(tok!=0).long()).last_hidden_state
                pooled=(torch.tensor(w,device=device)@z).cpu().numpy()
        for k,vals in zip('abc',pooled.transpose(1,0,2)):
            if k not in mem:mem[k]=np.empty((len(d),vals.shape[1]),np.float32)
            mem[k][ix]=vals
    np.savez(W/f'sgd_{b}_short.npz',**mem)
    print(b,'short done',flush=True)
if __name__=='__main__':
    for b in ['mini','t5']:run(b)
