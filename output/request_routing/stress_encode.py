from data import *
from transformers import AutoTokenizer,T5EncoderModel
from encode import check_model,DEVICE,batches
import torch,time

SCOPE=[
 'What matters here is {t}. The mention of {n} can be ignored.',
 'The mention of {n} can be ignored. What matters here is {t}.',
 'I am asking about {t}, even though the title says {n}.',
 'Even though the title says {n}, I am asking about {t}.',
]
INDEX=[
 'The options are {t} and {n}. Choose the former as the test.',
 'The options are {n} and {t}. Choose the latter as the test.',
 'Check property A. A means {t}. B means {n}.',
 'Check property B. A means {n}. B means {t}.',
]
ONE=['Is this an instance of {t}?','Check this pair for {t}.']
FREE=[
 ('If the first sentence is true, must the second also be true?',
  'If the first sentence is true, must the second be false?'),
 ('Does sentence 1 guarantee that sentence 2 is true?',
  'Does sentence 1 rule out the possibility that sentence 2 is true?'),
 ('Does the second statement follow from the first one?',
  'Does the second statement conflict with the first one?'),
 ('Taking the first claim as given, is the second claim necessarily correct?',
  'Taking the first claim as given, is the second claim necessarily wrong?'),
]
def build_extra(tok):
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    train,ids,_=build(tok)
    assert len(train)==4320
    out=[dict(r,selected=r['task']) for r in train if r['split']=='train']
    toks=ids[:len(out)]
    taken={int(r['index']) for r in train if r['split']=='new'}
    spec=json.loads((H.parent/'o4_direct/design.json').read_text())['tasks']['mnli']['rows']
    taken.update(q['index'] for q in spec[128:])
    raw=d.split('mnli','test')['Instances']
    norm=lambda s:' '.join(s.lower().split())
    seen={norm(r['input']) for r in d.split('mnli','train')['Instances']}|{norm(raw[i]['input']) for i in taken}
    counts=Counter()
    for i in np.random.default_rng(251227).permutation(len(raw)):
        i=int(i);x=raw[i]['input'];g=raw[i]['output']
        if norm(x) in seen or g not in (*TASK,'neutral') or counts[g]>=12 or len(seq(x))>100:continue
        seen.add(norm(x));counts[g]+=1
        for cat,frames in [('repeat',NEW),('scope',SCOPE),('index',INDEX),('one',ONE),('free',FREE)]:
            for k,frame in enumerate(frames):
                for j in (0,1):
                    if cat=='free':head=frame[j]+' Reply Yes or No.'
                    else:
                        rule=frame.format(t=TASK[j],n=TASK[1-j])
                        head='For the relation of sentence 2 to sentence 1, follow this rule. '+rule+' Answer Yes if the requested relation holds, otherwise No.'
                    h=seq(head)
                    spans={}
                    for a,name in enumerate(TASK):
                        z=seq(name)
                        pos=[b for b in range(len(h)) if h[b:b+len(z)]==z]
                        assert len(pos)==int(cat!='free' and (cat!='one' or a==j))
                        spans.update({f's{a}':pos[0] if pos else -1,f'e{a}':pos[0]+len(z) if pos else -1})
                    code=seq(head+'\n'+x+'\nOutput: ')+[1]
                    assert code[:len(h)]==h
                    out.append(dict(split=cat,index=i,gold=g,frame=k,task=j,name0=TASK[0],name1=TASK[1],head=head,
                                    hlen=len(h),**spans,hash=hashlib.sha256(x.encode()).hexdigest(),selected=j))
                    toks.append(code)
                if cat not in ('free','one'):assert sorted(toks[-1])==sorted(toks[-2])
        if sum(counts.values())==36:break
    assert len(out)==len(toks)==1840
    return out,toks

@torch.inference_mode()
def main():
    torch.set_num_threads(5);check_model()
    meta,tok=build_extra(AutoTokenizer.from_pretrained(C/'t5',local_files_only=True))
    save('stress_queries.csv',meta)
    model=T5EncoderModel.from_pretrained(C/'t5',local_files_only=True).eval().to(DEVICE)
    width=max(map(len,tok))
    hidden=np.lib.format.open_memmap(D/'tokens.npy',mode='w+',dtype=np.float32,shape=(len(tok),width,1024))
    start=time.time();n=0
    for ix,ids,mask in batches(tok,range(len(tok)),limit=2560):
        h=model(input_ids=ids,attention_mask=mask).last_hidden_state.cpu().numpy()
        for j,i in enumerate(ix):hidden[i,:len(tok[i])]=h[j,:len(tok[i])]
        n+=len(ix)
        if n%512<len(ix):print(n,time.time()-start,flush=True)
    hidden.flush()
    assert n==len(meta)
    np.savez(D/'stress.npz',lengths=np.array(list(map(len,tok))),tag=digest(H/'stress_queries.csv'),source=digest(H/'stress_encode.py'))
    print('done',n,width)
if __name__=='__main__':main()
