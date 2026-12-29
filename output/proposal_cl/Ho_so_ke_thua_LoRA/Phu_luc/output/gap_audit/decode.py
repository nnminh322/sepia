"""Greedy decoding from saved T5 LoRAs on the union of evaluation routes."""
from design import *
from encode import DEVICE,batches,check_model
from src.sigroute.evaluation.metrics_text import normalize_answer
from transformers import T5ForConditionalGeneration,AutoTokenizer
import torch, time
from collections import defaultdict

def needed():
    runs=combined()
    requests=defaultdict(set)
    for r in runs:
        t,i,k=r['task'],int(r['index']),r['prompt']
        names={r[x] for x in ('maha','multi','label','sig','rank0','header','embed')}|{t}
        for s in names:
            requests[s].add((t,i,k))
            requests[s].add((t,i,'original'))
    return requests

@torch.inference_mode()
def main(requests=None, dest="answers.csv"):
    check_model()
    torch.set_num_threads(5)
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    samples={(t,i,k):(y,text) for t,i,k,y,text in instances() if k!='alignment'}
    if requests is None:requests=needed()
    print('need',sum(len(v) for v in requests.values()),DEVICE,flush=True)
    start=time.time()
    model=T5ForConditionalGeneration.from_pretrained(TMP/'t5',local_files_only=True).eval()
    raw={}
    modules=dict(model.named_modules())
    for name,m in modules.items():
        if name.endswith(('Attention.q','Attention.v')):
            raw[name]=m.weight.detach().clone()
    assert len(raw)==144
    model.to(DEVICE)
    out=[]
    counts=[]
    for n,m in enumerate(ORDER,1):
        if not requests[m]:continue
        folder=RUN/(str(n)+'-'+m)/'saved_weights'
        def weights(f):
            return torch.load(folder/f,weights_only=True,map_location='cpu')
        a,b=weights('lora_weights_A.pt'),weights('lora_weights_B.pt')
        assert set(a)==set(b)==set(raw) and all(v.shape==(8,1024) for v in a.values())
        for name,w in raw.items():
            # Rank 8 and scale 32. Each LoRA is merged only into its original base.
            modules[name].weight.copy_(w+(32./8)*(b[name].float()@a[name].float()))
        keys=sorted(requests[m])
        tokens=[token_ids(tok,samples[key][1]) for key in keys]
        for idx,ids,mask in batches(tokens,range(len(keys))):
            y=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=50,num_beams=1,do_sample=False)
            texts=tok.batch_decode(y.cpu(),skip_special_tokens=True)
            for key_id,pred in zip(idx,texts):
                key=keys[key_id]
                t,i,k=key
                gold=normalize_answer(samples[key][0])
                response=normalize_answer(pred)
                out.append(dict(task=t,index=i,prompt=k,expert=m,gold=gold,prediction=response,em=int(gold==response)))
        print(m,len(keys),len(out),round(time.time()-start,1),flush=True)
        save(dest,out)
if __name__=='__main__':main()
