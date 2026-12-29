from pathlib import Path
import os,sys,json,hashlib,csv,re,collections,random
import numpy as np
from tokenizers import Tokenizer
H=Path(__file__).resolve().parent
A=Path(os.environ.setdefault('AGWORK',str(Path.home()/'Library/Caches/sepia-ag128')))
W=A/'id_ext'
W.mkdir(exist_ok=True)
ROOT=H.parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
def save(name,rows):
    with (H/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(name):
    with (H/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def norm(x):return ' '.join(re.findall(r'\w+',x.casefold()))
def dump(name,rows):
    print(name,collections.Counter((x['split'],x['view']) for x in rows),sum(len(x['ids']) for x in rows),flush=True)
    for s in ['train','test']:
        assert all(0<len(x['ids'])<=512 and x['ids'][-1]==1 for x in rows if x['split']==s)
    for fld in ('body_hash','input_hash'):
        assert not {x[fld] for x in rows if x['split']=='train'}&{x[fld] for x in rows if x['split']=='test'}
    save(name+'_index',[{k:v for k,v in x.items() if k not in ('ids','text')} for x in rows])
    (W/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False))
def add(rows,task,s,i,view,body,text,ids,h=0,cut=0,**kwargs):
    rows.append(dict(task=task,split=s,idx=i,view=view,body_hash=sha(norm(body).encode()),input_hash=sha(json.dumps(ids).encode()),length=len(ids),head=h,cut=int(cut),ids=ids,text=text,**kwargs))
