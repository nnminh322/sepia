from pathlib import Path
import sys,os,hashlib,json,re,csv,time
import numpy as np
H=Path(__file__).resolve().parent
OUT=H.parents[1]
sys.path.insert(0,str(OUT/'gap_audit'))
import design as d
from design import ORDER,OTHER,TMP
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def hashtext(s):return hashlib.sha256(s.encode()).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def paths():
    return [H/'protocol.md',H/'features.py',OUT/'o4_direct/design.json',OUT/'gap_audit/design.py',OUT/'gap_audit/samples.csv']
def tag():
    return hashlib.sha256(' '.join(map(sha,paths())).encode()).hexdigest()
def assemble(tok):
    spec=json.loads((OUT/'o4_direct/design.json').read_text())
    assert spec['order']==ORDER
    definitions={t:next(iter(d.split(t,'train')['Definition']),'').strip() for t in ORDER}
    def seq(txt):return tok.encode(txt,add_special_tokens=False,verbose=False)
    prefix={t:{'full':seq(s),'body':[],'clean':[]} for t,s in definitions.items()}
    for t in OTHER:
        prefix[t].update({k:seq(head[t]) for k,head in d.VERSIONS.items()})
        prefix[t]['swap']=prefix[OTHER[t]]['full']
    limit=511-max(len(z) for dic in prefix.values() for z in dic.values())
    fields=re.compile(r'(?im)^(?:sentence [12]|first sentence|second sentence|word|title|text|passage|paragraph|question|candidate answer|answer|a|b):[ \t]*')
    ids=[];idx={};meta=[]
    held=[r for r in d.read('samples.csv') if r['prompt']=='original']
    for t in ORDER:
        for split in ['train','test']:
            sets=d.split(t,split)
            assert next(iter(sets['Definition']),'').strip()==definitions[t]
            refs=spec['tasks'][t]['rows'][:128] if split=='train' else [r for r in held if r['task']==t]
            assert len(refs)==(128 if split=='train' else 48)
            for q in refs:
                n=int(q['index'])
                row=sets['Instances'][n]
                full=d.make(t,row,sets,'original')
                assert hashtext(full)==q['prompt_hash' if split=='train' else 'sha256']
                body=row['input']+'\nOutput: '
                plain=seq(body)
                untag=seq(fields.sub('',row['input'])+'\nOutput: ')
                assert seq(full)==prefix[t]['full']+plain
                views=['full','body','clean']
                if t in OTHER:views+=['A'] if split=='train' else ['A','B','shared','swap']
                for view in views:
                    raw=untag if view=='clean' else plain
                    z=tuple(prefix[t][view]+raw[:limit]+[1])
                    if z not in idx:idx[z]=len(ids);ids.append(z)
                    meta.append(dict(task=t,index=n,split=split,view=view,code=idx[z],cut=int(len(raw)>limit),
                                     cap=limit,tokens=len(z),token_sha=hashtext(json.dumps(z))))
    return meta,ids

def main():
    from encode import batches,check_model,DEVICE
    from transformers import T5EncoderModel,AutoTokenizer
    import torch
    d.verify();check_model()
    torch.set_num_threads(5)
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    meta,ids=assemble(tok)
    save(H/'index.csv',meta)
    print('VIEWS',len(meta),len(ids),'CAP',meta[0]['cap'],'tokens',sum(map(len,ids)),DEVICE,flush=True)
    model=T5EncoderModel.from_pretrained(TMP/'t5',local_files_only=True).eval().to(DEVICE)
    x=np.empty((len(ids),1024),np.float32)
    u=np.empty_like(x)
    start=time.monotonic();n=0;tick=500
    with torch.inference_mode():
        for points,xx,mask in batches(ids,range(len(ids))):
            raw=model.get_input_embeddings()(xx)
            hidden=model(input_ids=xx,attention_mask=mask).last_hidden_state
            for tgt,arr in [(x,hidden),(u,raw)]:
                tgt[points]=((arr*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)).cpu().numpy()
            n+=len(points)
            if n>=tick:
                print('encoded',n,'s',round(time.monotonic()-start,1),flush=True);tick+=500
    assert np.isfinite(x).all() and np.isfinite(u).all() and n==len(ids)
    path=TMP/'acl/probe.npz'
    np.savez(path,t5=x,lookup=u,index=sha(H/'index.csv'),tag=tag())
    print('DONE',path,sha(path),flush=True)
if __name__=='__main__':main()
