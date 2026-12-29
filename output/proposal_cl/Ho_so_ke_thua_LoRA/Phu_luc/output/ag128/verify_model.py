"""Compare token logits, NLL and an actual LoRA gradient with torch/transformers."""
from t5mlx import *
import gc
def reference():
    import torch
    from transformers import T5ForConditionalGeneration
    torch.set_num_threads(5)
    m=T5ForConditionalGeneration.from_pretrained(WORK/'t5',local_files_only=True).eval()
    m.requires_grad_(False)
    mats=np.load(WORK/'mnli-old.npz')
    names=sorted(k[:-2] for k in mats.files if k.endswith('.A'))
    def ad(s):
        return torch.tensor(np.stack([mats[n+'.'+s] for n in names]),requires_grad=True)
    a,b=ad('A'),ad('B')
    def hook(i):
        return lambda layer,x,out:out+4*((x[0]@a[i].T)@b[i].T)
    layer=dict(m.named_modules())
    for i,n in enumerate(names):layer[n].register_forward_hook(hook(i))
    rows=read_task('rte')['rows']
    x,y=data(rows,[0,1])
    tx,ty=torch.tensor(np.array(x)).long(),torch.tensor(np.array(y)).long()
    out=m(input_ids=tx,attention_mask=(tx!=0).long(),labels=ty.masked_fill(ty==0,-100),use_cache=False)
    out.loss.backward()
    np.savez(WORK/'ref.npz',x=tx.numpy(),y=ty.numpy(),logits=out.logits.detach().numpy(),loss=out.loss.item(),ga=a.grad.numpy(),gb=b.grad.numpy())
def check(dt):
    model=T5(dt)
    p=model.old('mnli')
    ref=np.load(WORK/'ref.npz')
    x,y=mx.array(ref['x'].astype('int32')),mx.array(ref['y'].astype('int32'))
    def objective(p):
        z=model.forward(x,y,p,False)
        lp=mx.take_along_axis(z,y[...,None],axis=-1)[...,0]-mx.logsumexp(z,axis=-1)
        return -mx.sum(lp*(y!=0))/mx.sum(y!=0),z
    (loss,z),(ga,gb)=mx.value_and_grad(objective)(p)
    mx.eval(loss,z,ga,gb)
    z=np.array(z)
    def cos(a,b):
        a,b=np.array(a).ravel(),np.array(b).ravel()
        return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    valid=ref['y']!=0
    v=dict(torch=float(ref['loss']),mlx=loss.item(),agreement=float((ref['logits'].argmax(-1)==z.argmax(-1))[valid].mean()),
           logit_cos=cos(z[valid],ref['logits'][valid]),A_cos=cos(ga,ref['ga']),B_cos=cos(gb,ref['gb']))
    print(str(dt),v,flush=True)
    assert v['logit_cos']>.997 and min(v['A_cos'],v['B_cos'])>.9
    return v
if __name__=='__main__':
    reference()
    gc.collect()
    results={}
    for dt in [mx.float32,mx.bfloat16]:
        results[str(dt)]=check(dt)
        gc.collect()
        mx.clear_cache()
    (DIR/'model_check.json').write_text(json.dumps(results,indent=2))
