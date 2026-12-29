"""Diagnostic on unchanged prompt/body pairs. No answer or list of allowed labels given to the decoder."""
from pathlib import Path
import sys,csv,json,random,hashlib,time
from collections import Counter
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'o4_direct'))
from sweep import mx,T5,frozen,Tokenizer,chunks,WORK,np
from src.sigroute.evaluation.metrics_text import normalize_answer
FAMS=[('imdb','sst2','amazon','yelp'),('mnli','cb','rte')]
REQ=dict(imdb='two',sst2='two',amazon='five',yelp='five',mnli='nli3',cb='nli3',rte='nli2')
def save(filename,rows):
    with (H/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0])); w.writeheader();w.writerows(rows)
def gold(i,t,label):
    if label=='-':return ''
    if REQ[i]==REQ[t]:return label.lower()
    if REQ[i]=='two' and label!='neutral':return 'good' if label.endswith('positive') else 'bad'
    if REQ[i]=='nli2' and label in ('contradiction','entailment'):return label
    if REQ[i]=='nli3' and label=='entailment':return label
    return ''
def prepare(tok,plan):
    data=H.parents[1]/'data/CL_Benchmark/Long_Sequence'
    heads={};test={}
    for t in REQ:
        def read(s):
            d=(data/t/(s+'.json')).read_bytes()
            assert hashlib.sha256(d).hexdigest()==plan['tasks'][t][s+'_sha']
            return json.loads(d)
        a=read('train');b=read('test')
        heads[t]=a['Definition'][0].strip()
        seen={r['input'] for r in a['Instances']}
        rr=random.Random(2026)
        x=list(range(len(a['Instances'])));rr.shuffle(x)
        y=[(j,r) for j,r in enumerate(b['Instances']) if r['input'] not in seen];rr.shuffle(y)
        test[t]=y[:30];assert len(test[t])==30
    rows=[]
    for group in FAMS:
        for i in group:
            for t in group:
                for j,r in test[t]:
                    text=heads[i]+'\n'+r['input']+'\nOutput: '
                    ids=tok.encode(text,add_special_tokens=False).ids
                    rows.append(dict(instruction=i,body=t,index=j,source_gold=r['output'],gold=gold(i,t,r['output']),cross=int(REQ[i]!=REQ[t]),truncated=int(len(ids)>511),ids=ids[:511]+[1]))
    assert sum(r['cross'] for r in rows)==360
    return rows
def main():
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'));tok.no_truncation()
    plan=json.loads((H.parent/'o4_direct/design.json').read_text())
    rows=prepare(tok,plan)
    print('eligible',Counter((r['cross'],REQ[r['instruction']],bool(r['gold'])) for r in rows),flush=True)
    model=T5();params=frozen(model,plan)
    start=time.time()
    for e in REQ:
        f=model.factors(params[e])
        indices=[j for j,r in enumerate(rows) if e in (r['instruction'],r['body'])]
        for ix in chunks(rows,indices,24):
            width=(max(len(rows[j]['ids']) for j in ix)+7)//8*8
            a=np.zeros((len(ix),width),np.int32)
            for k,j in enumerate(ix):a[k,:len(rows[j]['ids'])]=rows[j]['ids']
            ctx=model.encode(mx.array(a),f)
            cache={};dec=np.zeros((len(ix),1),np.int32);done=np.zeros(len(ix),bool)
            for _ in range(12):
                nxt=np.array(model.decode(ctx,mx.array(dec),f,cache=cache)[:,-1].argmax(-1)).astype('int32')
                nxt[done]=0;dec=np.column_stack([dec,nxt]);done|=nxt==1
                if done.all():break
            for k,j in enumerate(ix):
                r=rows[j]
                for key in ['instruction','body']:
                    if r[key]==e:
                        r['pred_'+key]=normalize_answer(tok.decode(dec[k,1:].tolist(),skip_special_tokens=True))
                        r['done_'+key]=int(done[k])
        print(e,len(indices),round(time.time()-start,1),flush=True)
    output=[]
    for a in rows:
        a.pop('ids')
        output.append({k:a[k] for k in sorted(a)})
    save('outputs.csv',output)
if __name__=='__main__':main()
