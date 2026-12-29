"""Role-specific means in the very same pass as access_v1, preserving token indices."""
from features import *
def extract(b):
    key,end=('t',24) if b=='t5' else ('b',6)
    data=load('sgd')
    tokenizer=Tokenizer.from_file(str(A/'t5/tokenizer.json' if key=='t' else W/'mini/tokenizer.json'))
    tokenizer.no_truncation();tokenizer.no_padding()
    segments=[]
    for r in data:
        enc=tokenizer.encode(r['c'],add_special_tokens=False)
        q0=int(key=='b');c0=q0+r['q'+key]
        assert r[key][c0:-1]==enc.ids
        s=r['c'].rindex('SYSTEM:');u=r['c'].rindex('USER:',0,s)
        ss,uu=[c0+next(j for j,(start,stop) in enumerate(enc.offsets) if stop>bound) for bound in (s,u)]
        segments.append([q0,c0,uu,ss,len(r[key])-1])
    if key=='t':
        sys.path.insert(0,str(H.parent/'id_ext'))
        from encode import T5,layers,mx
        model=T5()
    else:
        import torch
        from transformers import AutoModel
        torch.set_num_threads(4)
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=AutoModel.from_pretrained(W/'mini',local_files_only=True).eval().to(device)
    t=time.time();store={}
    for ix,a in batches([r[key] for r in data],3072 if key=='t' else 4096):
        p=np.arange(a.shape[1])[None,:]
        q,c,u,s,e=np.array(segments)[ix].T[:,:,None]
        mask=[(p>=i)&(p<j) for i,j in [(q,c),(u,s),(s,e),(u,e)]]
        weights=np.stack([v/v.sum(1,keepdims=True) for v in mask],1).astype(np.float32)
        def save_layer(j,v):
            for k,values in zip(('query','user','system','pair'),v.transpose(1,0,2)):
                name=k+str(j)
                if name not in store:store[name]=np.zeros((len(data),values.shape[-1]),np.float32)
                store[name][ix]=values
        if key=='t':
            for j,z in layers(model,mx.array(a)):
                if j in (18,24):save_layer(j,np.array(mx.array(weights)@z.astype(mx.float32)))
        else:
            with torch.inference_mode():
                ids=torch.tensor(a,dtype=torch.long,device=device)
                z=model(input_ids=ids,attention_mask=(ids!=0).long()).last_hidden_state
                save_layer(6,(torch.tensor(weights,device=device)@z).cpu().numpy())
    with np.load(W/f'sgd_{b}.npz') as old:
        diff=np.max(abs(store['query'+str(end)]-old['query'+str(end)]))
        print(b,'max diff',diff,'seconds',time.time()-t,flush=True)
        assert diff<1e-4
    np.savez(W/f'sgd_{b}_spans.npz',**store)
if __name__=='__main__':
    for b in sys.argv[1:]:extract(b)
