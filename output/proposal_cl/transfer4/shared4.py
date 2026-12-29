from pathlib import Path
import sys,time,os,json,csv,hashlib
P=Path(__file__).resolve().parent
O=P.parents[1]
Z=Path(os.environ['AGWORK'])/'transfer4'
sys.path.insert(0,str(P.parent/'lora_mechanism'))
from pilot import d,datasets,student,log,T5,ex,mx,WORK,np,Tokenizer,chunks,digest,save,write,score
SEEDS=[7,27]
DRAWS=[0,1]
SRC={'amazon':'yelp','rte':'mnli','cb':'mnli','yelp':'imdb'}
OTHER={'amazon':'mnli','yelp':'mnli','cb':'wic','rte':'wic'}
N=[16,32,64,128]
def read(p):return json.loads(p.read_text())
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def source(t,s,arm):
    if arm=='ind':return None
    if arm=='shuffle':
        key=f'{s}-shuffle-{SRC[t]}'
        path=Z/'weights'/f'{key}.npz'
        assert digest(path)==read(Z/'logs'/f'{key}.json')['sha256']
        z=mx.load(str(path))
        return z['A'],z['B']
    return student(SRC[t] if arm=='related' else OTHER[t],s)
