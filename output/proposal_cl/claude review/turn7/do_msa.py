"""MSA (arXiv 2603.28764, Alg. 2) cho cac nhanh LoRA tren encoder T5-Large. Da tap 2 chieu: noi suy song tuyen 4 cau (nhu thi nghiem SDXL).
Dau ra moi nhanh: G trung binh token (diem,2,2), G theo tung token, va bieu dien tai 4 goc de tinh CKA. Tham so: seed|goc, tep ra."""
import os,sys,json,time,numpy as np,torch
os.environ.setdefault('OUT','/tmp');sys.path.insert(0,os.environ['BE']);import build_encode as B
import sentencepiece as spm, torch.autograd.forward_ad as fa
torch.set_num_threads(int(os.environ.get('NT','2')));sp=spm.SentencePieceProcessor(os.environ['SPM'])
who,out=sys.argv[1:3];O=['mnli','cb','wic','copa','qqp','boolq','rte','imdb','yelp','amazon','sst2','dbpedia','agnews','multirc','yahoo']
run=B.encoder(os.environ['T5']);P=dict(zip(run.__code__.co_freevars,(c.cell_contents for c in run.__closure__)))['P']
if not os.environ.get('BF'):
    for k in P:P[k]=P[k].float()
torch.set_flush_denormal(True)
EM=P['shared.weight'].float();names=json.load(open(os.environ['MOD']))
K,N,LM=2,1,48;rng=np.random.default_rng(5);C=[]
for t in O:
    I=[i['input'] for i in json.load(open(f"{os.environ['DATA']}/{t}/train.json"))['Instances']];hd=(json.load(open(f"{os.environ['DATA']}/{t}/train.json"))['Definition'] or [''])[0].strip()
    for c in range(K):
        q=[sp.encode(I[j])[:LM] for j in rng.choice(len(I),4,replace=False)];L=min(map(len,q));e=torch.stack([EM[torch.tensor(x[:L])] for x in q])
        for p in rng.uniform(.2,.8,(N,2)):C.append((t,e,p))
f=lambda e,a,b:a*b*e[0]+(1-a)*b*e[1]+a*(1-b)*e[2]+(1-a)*(1-b)*e[3]
def enc(X,m):
    n,L,_=X.shape;P['shared.weight']=X.reshape(-1,1024).to(P['encoder.final_layer_norm.weight'].dtype);return run(torch.arange(n*L).view(n,L),m)[1]
def dem(xs):
    L=max(len(x) for x in xs);X=torch.zeros(len(xs),L,1024);m=torch.zeros(len(xs),L)
    for i,x in enumerate(xs):X[i,:len(x)]=x;m[i,:len(x)]=1
    return X,m
def jac(cs):
    # dao ham thuan (chinh xac) theo hai toa do cua tung diem, gom lo
    x,m=dem([f(e,a,b) for _,e,(a,b) in cs for _ in(0,1)]);d,_=dem([v for _,e,(a,b) in cs for v in(b*(e[0]-e[1])+(1-b)*(e[2]-e[3]),a*(e[0]-e[2])+(1-a)*(e[1]-e[3]))])
    with fa.dual_level():return fa.unpack_dual(enc(fa.make_dual(x,d),m)).tangent*m[...,None],m
Od=sorted(range(len(C)),key=lambda i:C[i][1].shape[1]);BS=int(os.environ.get('BS','10'))
def measure():
    g1,g2=np.zeros((len(C),2,2)),np.zeros((len(C),2,2))
    for k in range(0,len(Od),BS):
        ix=Od[k:k+BS];J,m=jac([C[i] for i in ix])
        for q,i in enumerate(ix):
            j=J[2*q:2*q+2];n=m[2*q].sum();u=j.sum(1)/n;g1[i]=(u@u.T).numpy();u=j.flatten(1);g2[i]=(u@u.T/n).numpy()
    V=[x for c in C[::N] for x in c[1]];H=[]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for k in range(0,len(V),30):X,m=dem(V[k:k+30]);H.append(((enc(X,m)*m[...,None]).sum(1)/m.sum(1,keepdim=True)).numpy())
    return g1,g2,np.concatenate(H)
R={};t0=time.time()
with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    for t in ([None] if who=='goc' else O):
        if t:
            z=np.load(f"{os.environ['LO']}/{who}-{t}.npz");old={}
            for i,n in enumerate(names):
                if n.startswith('encoder'):k=n+'.weight';old[k]=P[k];P[k]=(P[k].float()+4*torch.tensor(z['B'][i]@z['A'][i])).to(old[k].dtype)
        a,b,c=measure();R.update({f'{t}|g1':a,f'{t}|g2':b,f'{t}|H':c})
        if t:P.update(old)
        print(t,round(time.time()-t0,1),flush=True)
np.savez(out,task=[c[0] for c in C],**R)
