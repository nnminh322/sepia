"""Offline diagnostic on current-task training data, not a teacher-selection algorithm."""
from design import *
from encode import DEVICE,batches,check_model
from src.sigroute.expert.directed_teacher import kappa_from_token_logprobs
from transformers import T5ForConditionalGeneration,AutoTokenizer
import torch,time
from collections import defaultdict
CAL=12
EVAL=48

def sample():
    items={}
    requests=defaultdict(list)
    choices=read('teacher_pairs.csv')
    for r in read('teachers.csv'):
        if not int(r['assigned']):continue
        t=r['task']
        pool=[c['teacher'] for c in choices if c['task']==t and c['eligible']=='1']
        with np.load(TMP/f'select-{t}.npz',allow_pickle=False) as d:
            use,top,prox=d['use'],d['top'],d['prox']
        data=split(t,'train')
        perm=np.random.default_rng(7100+ORDER.index(t)).permutation(np.flatnonzero(use))
        seen=set()
        for j in perm:
            row=data['Instances'][j]
            if row['input'] in seen:continue
            seen.add(row['input'])
            group='cal' if len(seen)<=CAL else 'eval'
            key=(t,int(j))
            src=make(t,row,data,'original')
            assert ORDER[top[j]] in pool
            items[key]=(src,row['output'],group,ORDER[top[j]],prox[j])
            for u in pool+['base']:requests[u].append(key)
            if len(seen)==CAL+EVAL:break
        assert len(seen)==CAL+EVAL
    return items,requests

@torch.inference_mode()
def measure():
    check_model()
    torch.set_num_threads(5)
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    items,requests=sample()
    model=T5ForConditionalGeneration.from_pretrained(TMP/'t5',local_files_only=True).eval()
    raw={k:m.weight.detach().clone() for k,m in model.named_modules() if k.endswith(('Attention.q','Attention.v'))}
    assert len(raw)==144
    model.to(DEVICE)
    modules=dict(model.named_modules())
    out=[]
    start=time.time()
    for n,m in enumerate(['base']+ORDER):
        keys=requests[m]
        if not keys:continue
        if n:
            folder=RUN/(str(n)+'-'+m)/'saved_weights'
            a,b=[torch.load(folder/f'lora_weights_{id}.pt',map_location='cpu',weights_only=True) for id in 'AB']
            assert set(a)==set(b)==set(raw)
            for k,w in raw.items():modules[k].weight.copy_(w+4*(b[k].float()@a[k].float()))
        tokens=[token_ids(tok,items[key][0]) for key in keys]
        for block,ids,mask in batches(tokens,range(len(keys))):
            d=tok(text_target=[items[keys[i]][1] for i in block],padding=True,return_tensors='pt').to(DEVICE)
            y=d.input_ids
            scores=model(input_ids=ids,attention_mask=mask,labels=y).logits
            lp=scores.float().log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
            kappa=kappa_from_token_logprobs(lp,d.attention_mask.bool()).cpu().tolist()
            for i,p in zip(block,kappa):
                t,j=keys[i]
                _,_,group,selected,c=items[t,j]
                out.append(dict(task=t,index=j,split=group,selected=selected,prox=c,teacher=m,kappa=p))
        print(m,len(keys),len(out),round(time.time()-start,1),flush=True)
    save('support.csv',out)
if __name__=='__main__':measure()
