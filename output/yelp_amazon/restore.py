"""Recreate the A-G Amazon input cache and only the Yelp teacher if missing."""
from pathlib import Path
import sys,json,os,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
AG=HERE.parent/'ag128'
sys.path[:0]=[str(AG),str(HERE.parent/'gap_audit')]
from design import TMP,RUN,split,make,token_ids,verify
def main():
    verify()
    inputs=TMP/'amazon.json'; logits=TMP/'amazon-yelp.npy'; adapter=TMP/'yelp-old.npz'
    if inputs.exists() and logits.exists() and adapter.exists():return
    from transformers import AutoTokenizer
    import torch
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    orig=split('amazon','train')
    rows=[]
    ref=json.loads((AG/'amazon.json').read_text())
    for r in ref['rows']:
        row=orig['Instances'][r['index']]
        prompt=make('amazon',row,orig,'original')
        assert hashlib.sha256(prompt.encode()).hexdigest()==r['prompt_hash'] and r['gold']==row['output']
        new={}
        for k,v in r.items():
            if k=='y':new['ids']=token_ids(tok,prompt)
            new[k]=v
        rows.append(new)
    ref['rows']=rows
    if not inputs.exists():inputs.write_text(json.dumps(ref))
    else:assert ref==json.loads(inputs.read_text())
    if not adapter.exists():
        params={}
        for tag in 'AB':
            key=f'9-yelp/saved_weights/lora_weights_{tag}.pt'
            path=RUN/key
            assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((AG/'checkpoints.json').read_text())[key]
            p=torch.load(path,map_location='cpu',weights_only=True)
            params.update({k+'.'+tag:v.float().numpy() for k,v in p.items()})
        np.savez(adapter,**params)
    if not logits.exists():
        from t5mlx import T5,data,chunks,mx
        model=T5()
        p=model.old('yelp')
        z=np.zeros((128,3,32128),np.float16)
        for idx in chunks(rows,range(128),batch=8):
            x,y=data(rows,idx)
            z[idx,:y.shape[1]]=np.array(model.forward(x,y,p).astype(mx.float16))
        np.save(logits,z)
if __name__=='__main__':main()
