from common import *
T=Tokenizer.from_file(str(A/'t5/tokenizer.json'))
def tok(x):return T.encode(x,add_special_tokens=False).ids
def build(name):
    rng=random.Random(815)
    seen=set();rows=[]
    for s in ('train','test'):
        groups=collections.defaultdict(list)
        if name=='bank':
            with (W/f'bank_{s}.csv').open() as f:items=[(r['text'],r['category']) for r in csv.DictReader(f)]
        elif name=='clinc':items=json.loads((W/'clinc_source.json').read_text())[s]
        else:
            for p in sorted((ROOT/'data/CL_Benchmark/SuperNI').glob(f'*/{s}.json')):
                ds=json.loads(p.read_text())
                for i,r in enumerate(ds['Instances']):groups[p.parent.name].append((i,r['input'],ds['Definition'][0].strip()))
        if name!='super':
            for i,(x,t) in enumerate(items):groups[t].append((i,x,''))
        for t,g in sorted(groups.items()):
            rng.shuffle(g);n=0
            for i,x,d in g:
                if not norm(x) or norm(x) in seen:continue
                if name=='super':
                    header='Definition: '+d+'\n\n'
                    body='Now complete the following example -\nInput: '+x+'\nOutput: '
                    head,z=tok(header),tok(body)
                    assert head+z==tok(header+body)
                    cap=511-len(head);ids=z[:cap]+[1]
                    if any(tuple(q) in seen for q in [ids,head+ids]):continue
                    seen.update([tuple(ids),tuple(head+ids)])
                    for v,q in [('native',head),('body',[])]:
                        add(rows,t,s,i,v,x,T.decode(q+ids),q+ids,len(q),len(z)>cap)
                else:
                    ids=tok(x)+[1]
                    if tuple(ids) in seen:continue
                    seen.add(tuple(ids))
                    add(rows,t,s,i,'native',x,T.decode(ids),ids)
                seen.add(norm(x));n+=1
                if n==(16 if s=='test' else (32 if name=='super' else 24)):break
            if n<(16 if s=='test' else (32 if name=='super' else 24)):print('short',t,s,n)
    dump(name,rows)
if __name__=='__main__':
    for name in ('bank','clinc','super'):build(name)
