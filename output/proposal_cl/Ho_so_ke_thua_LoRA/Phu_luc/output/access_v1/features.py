from base import *
import time
def batches(data,limit):
    order=sorted(range(len(data)),key=lambda i:-len(data[i]))
    n=0
    while n<len(order):
        l=(len(data[order[n]])+7)//8*8
        ix=order[n:n+min(96,max(1,limit//l))]
        t=np.zeros((len(ix),l),np.int32)
        for j,i in enumerate(ix):t[j,:len(data[i])]=data[i]
        yield ix,t
        n+=len(ix)
def run(d,backbone,model):
    start=time.time()
    raw=(W/(d+'_rows.json')).read_bytes()
    rows=json.loads(raw)
    key='t' if backbone=='t5' else 'b'
    local=bool(rows[0]['qt'])
    tag=digest(raw+Path(__file__).read_bytes()+(H.parent/'id_ext/encode.py').read_bytes()+(H.parent/'ag128/t5mlx.py').read_bytes())
    dest=W/f'{d}_{backbone}.npz'
    if dest.exists():
        with np.load(dest) as f:
            if f['tag']==tag:return
    store={}
    def put(k,v):
        if k not in store:store[k]=np.zeros((len(rows),v.shape[1]),np.float32)
        store[k][ix]=v
    for mode in (['full','only'] if local else ['full']):
        items=[q[key] if mode=='full' else q[key][:q['q'+key]+int(key=='b')]+[q[key][-1]] for q in rows]
        done=0
        for ix,a in batches(items,3072 if key=='t' else 4096):
            length=(a!=0).sum(1)
            pos=np.arange(a.shape[1])[None,:]
            masks={'full':a!=0}
            if local:
                query=(pos>=int(key=='b'))&(pos<np.array([rows[i]['q'+key] for i in ix])[:,None]+int(key=='b'))
                masks={'only':a!=0} if mode=='only' else dict(full=a!=0,query=query,context=(a!=0)&~query&(pos<length[:,None]-1)&(pos>=int(key=='b')))
            weights=np.stack([v/v.sum(1,keepdims=True) for v in masks.values()],1).astype(np.float32)
            if key=='t':
                tokens=mx.array(a);w=mx.array(weights)
                for j,z in layers(model,tokens):
                    if j==12 or mode=='only' and j!=24:continue
                    pooled=np.array(w@z.astype(mx.float32))
                    for l,k in enumerate(masks):put(f'{k}{j}',pooled[:,l])
                if done==0:
                    ref,_=model.encode(tokens,{})
                    np.testing.assert_allclose(np.array(ref.astype(mx.float32)),np.array(z.astype(mx.float32)),atol=1e-6)
            else:
                with torch.inference_mode():
                    ids=torch.tensor(a,dtype=torch.long,device=device)
                    z=model(input_ids=ids,attention_mask=(ids!=0).long()).last_hidden_state
                    vals=(torch.tensor(weights,device=device)@z).cpu().numpy()
                    for l,k in enumerate(masks):put(f'{k}6',vals[:,l])
            done+=len(ix)
            if done%500<len(ix) or done==len(rows):print(d,mode,done,round(time.time()-start,1),flush=True)
    assert all(np.isfinite(v).all() for v in store.values())
    with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,tag=tag,**store)
    dest.with_suffix('.tmp').replace(dest)
    if key=='t':mx.clear_cache()
if __name__=='__main__':
    b=sys.argv[1]
    if b=='t5':
        sys.path.insert(0,str(H.parent/'id_ext'))
        from encode import T5,layers,mx
        model=T5()
    else:
        assert b=='mini'
        import torch
        from transformers import AutoModel
        torch.set_num_threads(4)
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=AutoModel.from_pretrained(W/'mini',local_files_only=True).eval().to(device)
    for d in sys.argv[2:] or datasets:run(d,b,model)
