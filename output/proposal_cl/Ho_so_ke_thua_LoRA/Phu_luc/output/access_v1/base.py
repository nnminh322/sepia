import sys,os,csv,hashlib,random,json,collections,re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
H=Path(__file__).resolve().parent
A=Path(os.environ.setdefault('AGWORK',str(Path.home()/'Library/Caches/sepia-ag128')))
W=A/'access_v1'
W.mkdir(exist_ok=True)
seeds=[7,27,47,71,97]
trace_orders=[['C-STANCE','FOMC','MeetingBank','Py150','ScienceQA','NumGLUE-cm','NumGLUE-ds','20Minuten'],['NumGLUE-cm','NumGLUE-ds','FOMC','20Minuten','C-STANCE','Py150','MeetingBank','ScienceQA']]
datasets=['trace','sgd','quail','mmlu']
def digest(x):return hashlib.sha256(x).hexdigest()
def save(k,rows):
    with (H/(k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def read(k):
    with (H/(k+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def norm(x):return ' '.join(x.lower().split())
def load(d):return json.loads((W/(d+'_rows.json')).read_bytes())
def sets(d,rows,seed):
    labels=sorted({r['label'] for r in rows})
    y=np.array([labels.index(q['label']) for q in rows])
    pool=np.array([i for i,q in enumerate(rows) if q['split']=='support'])
    test=np.array([i for i,q in enumerate(rows) if q['split']=='eval'])
    k={'trace':64,'quail':64,'mmlu':8,'sgd':min(np.bincount(y[pool]))//2}[d]
    rng=np.random.default_rng(seed)
    tr=np.concatenate([rng.choice(pool[y[pool]==j],k,replace=False) for j in range(len(labels))])
    return labels,y,tr,test
