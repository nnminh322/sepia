"""Ma hoa them cau Yelp, Amazon (co nhan) bang encoder T5 goc de do duong hoc toi 1500 nhan. Tham so: task, tep ra."""
import os,sys,json,time,numpy as np,torch
sys.path.insert(0,os.environ['BE']);import build_encode as B
import sentencepiece as spm
torch.set_num_threads(4);sp=spm.SentencePieceProcessor(os.environ['SPM']);t,out=sys.argv[1:3];R=[];used={q['index'] for q in json.load(open(os.environ['G']+'/o4_direct/design.json'))['tasks'][t]['rows'][:128]}
for s,N in(('train',1500),('test',700)):
    D=json.load(open(f"{os.environ['DATA']}/{t}/{s}.json"));h=D['Definition'][0].strip()+'\n';I=D['Instances'];o=[j for j in np.random.default_rng(3).permutation(len(I)) if s=='test' or j not in used][:N]
    R+=[(s=='train',I[j]['output'],sp.encode(h+I[j]['input']+'\nOutput: ')[:511]+[1]) for j in o]
n=np.array([len(r[2]) for r in R]);o=np.argsort(n);X=np.zeros((len(R),1024),np.float32);run=B.encoder(os.environ['T5']);t0=time.time();k=0
with torch.inference_mode():
    while k<len(o):
        bs=max(1,min(48,8000//n[o[min(k+47,len(o)-1)]]));b=o[k:k+bs];k+=bs;L=n[b].max();ids=torch.zeros(len(b),L,dtype=torch.long);m=torch.zeros(len(b),L)
        for j,i in enumerate(b):ids[j,:n[i]]=torch.tensor(R[i][2]);m[j,:n[i]]=1
        X[b]=((run(ids,m)[1]*m[...,None]).sum(1)/m.sum(1,keepdim=True)).numpy()
np.savez(out,X=X,tr=np.array([r[0] for r in R]),y=np.array([r[1] for r in R]));print(t,len(R),n.mean(),time.time()-t0)
