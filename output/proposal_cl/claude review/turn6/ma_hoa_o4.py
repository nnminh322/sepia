"""Trung binh token encoder T5-Large goc cho dung cac cau O4 cua o4_readout. Kiem tra bang prompt_hash/token_hash.
Bien moi truong: DATA, T5, SPM, BE (thu muc build_encode.py), G (thu muc o4_direct/), RA (npz dau ra)."""
import os,sys,json,hashlib,time,numpy as np,torch
sys.path.insert(0,os.environ['BE']);import build_encode as B
import sentencepiece as spm
torch.set_num_threads(4);sp=spm.SentencePieceProcessor(os.environ['SPM']);sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
d=json.load(open(os.environ['G']+'/o4_direct/design.json'));R=[];tok=0
for t in d['order']:
    S=[json.load(open(f"{os.environ['DATA']}/{t}/{s}.json")) for s in('train','test')];r=d['tasks'][t]['rows']
    for k,q in enumerate(r):
        D=S[k>=128];h=D['Definition'][0].strip() if D['Definition'] else ''
        x=(h+'\n' if h else '')+D['Instances'][q['index']]['input']+'\nOutput: '
        assert sha(x)==q['prompt_hash'],(t,k)
        i=sp.encode(x)[:511]+[1];tok+=sha(json.dumps(i))==q['token_hash'];R.append((t,k,i))
print(len(R),'cau, khop token',tok,flush=True)
run=B.encoder(os.environ['T5']);n=np.array([len(i) for *_,i in R]);o=np.argsort(n);X=np.zeros((len(R),1024),np.float32);k=0;t0=time.time()
with torch.inference_mode():
    while k<len(o):
        bs=max(1,min(48,8000//n[o[min(k+47,len(o)-1)]]));b=o[k:k+bs];k+=bs;L=n[b].max();ids=torch.zeros(len(b),L,dtype=torch.long);m=torch.zeros(len(b),L)
        for j,i in enumerate(b):ids[j,:n[i]]=torch.tensor(R[i][2]);m[j,:n[i]]=1
        X[b]=((run(ids,m)[1]*m[...,None]).sum(1)/m.sum(1,keepdim=True)).numpy()
np.savez(os.environ['RA'],**{t:X[[i for i,q in enumerate(R) if q[0]==t]] for t in d['order']});print('xong',time.time()-t0)
