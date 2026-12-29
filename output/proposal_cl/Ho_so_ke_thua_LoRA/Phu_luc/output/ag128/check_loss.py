"""Check MLX supervised and KD values/gradients against the repo PyTorch implementation."""
from train import *
import sys,torch,torch.nn.functional as F
sys.path.insert(0,str(DIR.parents[1]))
from src.sigroute.expert.directed_teacher import directed_reclaim_term,DRConfig
def check(t):
    rows,files=load(t)
    idx=list(range(8))
    _,y=data(rows,idx)
    v=np.array([rows[i]['raw'] for i in idx],dtype=np.float32)
    w=np.clip(1+.5*(v/v.mean()-1),.5,3)
    eps=.05*float(np.mean([rows[i]['boundary'] for i in idx]))
    a=np.zeros((*y.shape,32128),dtype=np.float32)
    for j,i in enumerate(idx):
        u=rows[i]['F']
        if u:a[j]=files[u][i,:y.shape[1]]
    n=sum(bool(rows[i]['F']) for i in idx)
    coeff=np.array([rows[i]['coef']['F'] for i in idx],dtype=np.float32)
    sample=np.random.default_rng(7).normal(size=a.shape).astype('float32')
    def fn(z):return loss_parts(z,y,mx.array(w),eps,mx.array(a),mx.array(coeff),n)
    actual,g=mx.value_and_grad(fn)(mx.array(sample))
    z=torch.tensor(sample,requires_grad=True)
    targets=torch.tensor(np.array(y),dtype=torch.long)
    mask=targets.ne(0)
    ce=F.cross_entropy(z.permute(0,2,1),targets,reduction='none',label_smoothing=eps)
    sup=(torch.tensor(w)*((ce*mask).sum(1)/mask.sum(1))).sum()/torch.tensor(w).sum()
    teacher=torch.tensor(a)
    lp=teacher.log_softmax(-1).gather(-1,targets[...,None])[...,0]
    gate=torch.tensor([float(bool(rows[i]['F'])) for i in idx])
    prox=torch.tensor([rows[i]['prox'] for i in idx])
    kd=directed_reclaim_term(z,teacher,lp,mask,gate,prox,DRConfig(enabled=True))
    (sup+kd).backward()
    error=float(np.max(np.abs(z.grad.numpy()-np.array(g))))
    print(t,[v.item() for v in actual],sup.item(),kd.item(),error)
    np.testing.assert_allclose([v.item() for v in actual],[float(sup.detach()+kd.detach()),float(sup.detach()),float(kd.detach())],atol=.00001,rtol=.0001)
    assert error<1e-5
    return dict(task=t,ce_reference=sup.item(),kd_reference=kd.item(),ce_mlx=actual[1].item(),kd_mlx=actual[2].item(),max_grad_error=error)
if __name__=='__main__':
    torch.set_num_threads(2)
    out=[check(t) for t in TASKS]
    (DIR/'loss_check.json').write_text(json.dumps(out,indent=2))
