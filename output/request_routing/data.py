"""Matched instructions on actual MNLI bodies. No task or class tags are sent to the encoder."""
import csv, json, os, re, sys, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
C=Path(os.environ.get('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))
D=C/'request_routing'
D.mkdir(exist_ok=True)
os.environ.setdefault('GAP_TMP',str(C))
sys.path.insert(0,str(H.parent/'gap_audit'))
import design as d
TRAIN=[
 'Test for {t}, not {n}.',
 'Ignore {n} and check for {t}.',
 'The requested relation is {t}. Disregard {n}.',
 'Do not test for {n}. Look for {t}.',
]
NEW=[
 'Decide whether {t} holds. Leave {n} aside.',
 'Leave {n} aside. Decide whether {t} holds.',
 'The question concerns {t} rather than {n}.',
 'Rather than {n}, the question concerns {t}.',
 'Of the two relations, {t} is relevant and {n} is irrelevant.',
 'Of the two relations, {n} is irrelevant and {t} is relevant.',
 'Use the first relation in this list: {t}, {n}.',
 'Use the second relation in this list: {n}, {t}.',
]
SIMPLE=['Does the pair exhibit {t}?']
TASK=('entailment','contradiction')
ALIAS=('logical implication','logical inconsistency')
AUX=[('price','quality'),('speed','safety'),('service','location'),('color','size')]
def save(name,rows):
    with (H/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(tok):
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    spec=json.loads((H.parent/'o4_direct/design.json').read_text())['tasks']['mnli']['rows']
    norm=lambda s:' '.join(s.lower().split())
    train=d.split('mnli','train')['Instances']
    test=d.split('mnli','test')['Instances']
    blocked={norm(train[q['index']]['input']) for q in spec[:128]}
    held={norm(row['input']) for row in train}|{norm(test[q['index']]['input']) for q in spec[128:]}
    rng=np.random.default_rng(251226)
    def pick(rows,banned,limits):
        records=[];counts=Counter()
        for i in rng.permutation(len(rows)):
            item=rows[i]; y=item['output']; x=item['input']
            if counts[y]>=limits.get(y,0) or norm(x) in banned or len(seq(x))>100:continue
            records.append((int(i),y,x));counts[y]+=1;banned.add(norm(x))
            if len(records)==sum(limits.values()):break
        assert counts==limits
        return records
    tr=pick(train,blocked,dict(entailment=43,contradiction=43,neutral=42))
    te=pick(test,held,dict(entailment=32,contradiction=32,neutral=32))
    assert not {norm(x) for _,_,x in tr}&{norm(x) for _,_,x in te}
    meta=[]; tokens=[]
    def pair(split,i,gold,x,frame,k,names,kind='nli'):
        for target in (0,1):
            rule=frame.format(t=names[target],n=names[1-target])
            prefix=('For the relation of sentence 2 to sentence 1, follow this rule. ' if kind=='nli'
                    else 'For these product reviews, follow this rule. ')
            head=prefix+rule+' Answer Yes if the requested relation holds, otherwise No.' if kind=='nli' else prefix+rule+' Does the review discuss the requested feature? Answer Yes or No.'
            text=head+'\n'+x+'\nOutput: '
            ids=seq(text)+[1]; h=seq(head)
            assert ids[:len(h)]==h and len(ids)<512
            spans={}
            for j,name in enumerate(names):
                code=seq(name)
                pos=[a for a in range(len(h)) if h[a:a+len(code)]==code]
                if j!=target and split=='single':
                    spans.update({f's{j}':-1,f'e{j}':-1});continue
                assert len(pos)==1,(pos,name,head)
                spans.update({f's{j}':pos[0],f'e{j}':pos[0]+len(code)})
            meta.append(dict(split=split,index=i,gold=gold,frame=k,task=target,name0=names[0],name1=names[1],
                             head=head,hlen=len(h),**spans,hash=hashlib.sha256(x.encode()).hexdigest()))
            tokens.append(ids)
        if split!='single':assert sorted(tokens[-2])==sorted(tokens[-1])
    for k,(i,g,x) in enumerate(tr):pair('train',i,g,x,TRAIN[k%4],k%4,TASK)
    for i,g,x in te:
        for split,frames,names in [('seen',TRAIN,TASK),('new',NEW,TASK),('alias',NEW,ALIAS),('single',SIMPLE,TASK)]:
            for k,frame in enumerate(frames):pair(split,i,g,x,frame,k,names)
    for j,names in enumerate(AUX):
        for k,frame in enumerate(TRAIN):
            pair('aux',j,'','The item arrived on time and looks good.',frame,k,names,'aux')
    return meta,tokens,te
if __name__=='__main__':
    from transformers import AutoTokenizer
    meta,tokens,te=build(AutoTokenizer.from_pretrained(C/'t5',local_files_only=True))
    print(len(meta),len(tokens),sum(map(len,tokens)),len(te))
