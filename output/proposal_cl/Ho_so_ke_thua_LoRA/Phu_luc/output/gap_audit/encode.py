"""Re-encode original and rewritten inputs, with independent cache alignment checks."""
from design import *
import torch,time
from transformers import T5EncoderModel, AutoTokenizer
DEVICE=os.environ.get('DEVICE','mps' if torch.backends.mps.is_available() else 'cpu')
def batches(tokens,inds,limit=3072):
    order=sorted(inds,key=lambda i:len(tokens[i]),reverse=True)
    start=0
    while start<len(order):
        width=((len(tokens[order[start]])+31)//32)*32
        block=order[start:start+min(32,max(1,limit//width))]
        a=np.zeros((len(block),width),dtype=np.int64)
        for i,rowid in enumerate(block):
            a[i,:len(tokens[rowid])]=tokens[rowid]
        ids=torch.from_numpy(a).to(DEVICE)
        yield block,ids,ids.ne(0).long()
        start+=len(block)
def check_model():
    p=TMP/'t5/model.safetensors'
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**23),b''):h.update(b)
    assert h.hexdigest()=='bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32'

@torch.inference_mode()
def encode():
    check_model()
    torch.set_num_threads(5)
    tokenizer=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    samples=instances()
    tokens=[token_ids(tokenizer,r[4],r[2]=='alignment') for r in samples]
    print('encode',DEVICE,len(samples),sum(map(len,tokens)),flush=True)
    model=T5EncoderModel.from_pretrained(TMP/'t5',local_files_only=True).eval().to(DEVICE)
    z=np.empty((len(samples),1024),dtype=np.float32)
    checks=[]
    start=time.perf_counter()
    for check in [True,False]:
        count=0
        for idx,ids,mask in batches(tokens,[i for i,r in enumerate(samples) if (r[2]=='alignment')==check]):
            h=model(input_ids=ids,attention_mask=mask).last_hidden_state
            x=((h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)).cpu().numpy()
            assert np.isfinite(x).all()
            z[idx]=x
            count+=len(idx)
            if count%128< len(idx) or check:
                print('anchors' if check else 'queries',count,round(time.perf_counter()-start,2),flush=True)
        if check:
            for i,(t,j,k,_,_) in enumerate(samples):
                if k!='alignment':continue
                old=train_cache(t)[j]
                checks.append(dict(task=t,index=j,relative_l2=float(np.linalg.norm(z[i]-old)/np.linalg.norm(old))))
            print('max anchor rel err',max(r['relative_l2'] for r in checks),flush=True)
            save('alignment.csv',checks)
            assert np.median([r['relative_l2'] for r in checks])<.002
    np.save(TMP/'temp.npy',z)
    (TMP/'temp.npy').replace(TMP/'emb.npy')
    print('complete',len(samples),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':encode()
