"""Common protocol for routing and counterfactual decoding."""
import csv, json, os, sys, hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
ARCHIVE=Path(os.environ.get('SIG_ARCHIVE',Path.home()/'Desktop/sepia'))
CACHE=ARCHIVE/'embeddings_t5/t5-large/Long_Sequence'
RUN=ARCHIVE/'logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs'
DATA=ROOT/'data/CL_Benchmark/Long_Sequence'
ORDER=[t['dataset name'] for t in json.loads((ROOT/'data/t5_configs/gen_script_long_order4_t5_configs/yahoo/test_tasks.json').read_bytes())['Long_Sequence']]
TMP=Path(os.environ['GAP_TMP'])
N=48
SEED=202612
FIVE='very negative, negative, neutral, positive, very positive'
PAIRS=[('yelp','amazon',f'Rate the sentiment of this review. Pick one label from {FIVE}.'),
       ('imdb','sst2','Classify this text as Good or Bad based on the sentiment expressed.'),
       ('mnli','cb','Decide whether sentence 2 follows from sentence 1, contradicts it, or is neutral. Reply with entailment, contradiction, or neutral.')]
OTHER={left:right for a,b,_ in PAIRS for left,right in [(a,b),(b,a)]}
SHARED={name:s for a,b,s in PAIRS for name in [a,b]}
A={'imdb':'Determine the sentiment polarity of the movie review below.',
   'sst2':'Judge the sentiment conveyed by the following text.',
   'amazon':f'Classify the sentiment of this online shopping review using one of these categories: {FIVE}.',
   'yelp':f'Determine the sentiment in the restaurant review below. Choose from {FIVE}.',
   'mnli':'Identify the logical relation between sentence 1 and sentence 2. Pick contradiction, entailment, or neutral.',
   'cb':'What relationship holds between sentence 1 and sentence 2?'}
B={'imdb':'Did the reviewer like the film? Assess the overall tone of the review.',
   'sst2':'What opinion does the author express in this text, favorable or unfavorable?',
   'amazon':f'How does the customer feel about the product they bought online? Reply with a single rating ({FIVE}).',
   'yelp':f'How does the diner feel about this restaurant? Assign a sentiment rating ({FIVE}).',
   'mnli':'Given the first sentence, does the second sentence follow, conflict with it, or remain undecided? Use entailment, contradiction, or neutral.',
   'cb':'How are the two statements related in meaning?'}
VERSIONS={'A':A,'B':B,'shared':SHARED}
def save(name,rows):
    p=HERE/name
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))
def split(t,s):
    return json.loads((DATA/t/(s+'.json')).read_bytes())
def train_cache(t):
    with np.load(CACHE/t/'train.npz',allow_pickle=False) as f:return f['embeddings']
def make(t,row,d,kind):
    head=d['Definition'][0].strip() if d['Definition'] else ''
    if kind in VERSIONS:head=VERSIONS[kind][t]
    return (head+'\n' if head else '')+row['input']+'\nOutput: '
def instances():
    rows=[]
    for i,t in enumerate(ORDER):
        train,test=split(t,'train'),split(t,'test')
        seen={item['input'] for item in train['Instances']}
        pick=np.random.default_rng(SEED+i).permutation(len(test['Instances']))
        count=0
        for j in pick:
            r=test['Instances'][j]
            if r['input'] in seen or not r['output'].strip('- '):continue
            seen.add(r['input'])
            for kind in ['original']+(list(VERSIONS) if t in OTHER else []):
                rows.append((t,int(j),kind,r['output'],make(t,r,test,kind)))
            count+=1
            if count==N:break
        assert count==N,(t,count)
        for j in (0,len(train['Instances'])//2,len(train['Instances'])-1):
            r=train['Instances'][j]
            rows.append((t,j,'alignment',r['output'],make(t,r,train,'original')))
    return rows
def token_ids(tokenizer,text,training=False):
    ids=tokenizer.encode(text,verbose=False)
    if len(ids)>512:
        if training: return tokenizer.encode(text,truncation=True,max_length=512)
        text=tokenizer.decode(ids[:512],skip_special_tokens=True)
        ids=tokenizer.encode(text,truncation=True,max_length=512)
    return ids
def verify():
    for r in read('../resubmit/inputs.csv'):
        t=r['task']
        for p,k in [(CACHE/t/'train.npz','npz_sha256'),(DATA/t/'train.json','train_sha256')]:
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r[k]
    for name,digest in {
        'config.json':'3ae9083d31e82430ac5ffaf87af48e4a39758c8911d33837b0d01d423fc50eeb',
        'spiece.model':'d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86',
        'tokenizer.json':'d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066',
    }.items():
        assert hashlib.sha256((TMP/'t5'/name).read_bytes()).hexdigest()==digest
if __name__=='__main__':
    verify()
    rows=instances()
    print('samples incl. anchors',len(rows))
    save('samples.csv',[dict(task=t,index=j,prompt=k,sha256=hashlib.sha256(s.encode()).hexdigest())
                        for t,j,k,y,s in rows if k!='alignment'])

def combined():
    rows=read('routes.csv')
    emb=read('embedding.csv')
    assert len(rows)==len(emb)
    for r,e in zip(rows,emb):
        assert all(r[k]==e[k] for k in ['task','index','prompt'])
        r['embed']=e['embed']
    return rows
