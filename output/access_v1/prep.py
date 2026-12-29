from base import *
import tarfile
T=Tokenizer.from_file(str(A/'t5/tokenizer.json'))
B=Tokenizer.from_file(str(W/'mini/tokenizer.json'));B.no_truncation();B.no_padding()
def ids(t,x):return t.encode(x,add_special_tokens=False).ids
def measure(s):return digest(norm(s).encode())
def source(d):
    pts=collections.defaultdict(list)
    if d=='trace':
        root=Path(os.environ.get('TRACE_DIR',Path.home()/'Desktop/sepia/TRACE-Benchmark/LLM-CL-Benchmark_5000'))
        trace=[]
        for name in trace_orders[0]:
            for s,j in [('train',0),('test',1)]:
                raw=(root/name/(s+'.json')).read_bytes()
                trace.append(dict(task=name,split=s,sha=digest(raw)))
                for i,a in enumerate(json.loads(raw)):
                    pts[j,name].append((str(i),a['prompt'].strip(),'',name+str(i),''))
        save('trace_sources',trace)
    if d=='mmlu':
        sys.path.insert(0,str(W/'dep'))
        import pyarrow.parquet as pq
        for s in ('dev','validation','test'):
            for i,z in enumerate(pq.read_table(W/(s+'.parquet')).to_pylist()):
                text=z['question'].strip()+'\n'+'\n'.join(chr(65+j)+'. '+x for j,x in enumerate(z['choices']))
                pts[int(s=='test'),z['subject']].append((s+str(i),text,'',s+str(i),''))
    if d=='quail':
        for j,s in enumerate(('train','dev')):
            for l in (W/(s+'.jsonl')).read_text().splitlines():
                a=json.loads(l);pts[j,a['question_type']].append((a['id'],a['question'].strip(),a['context'].strip(),measure(a['context'])[:24],''))
    if d=='sgd':
        with tarfile.open(W/'sgd.tgz') as tar:
            for m in tar:
                if not re.search(r'/(train|test)/dialogues_\d+.json$',m.name):continue
                j=int('/test/' in m.name)
                for a in json.load(tar.extractfile(m)):
                    group=a['dialogue_id'];prev='';seen=set();hist=[]
                    for i,u in enumerate(a['turns']):
                        text=u['utterance'].strip()
                        if u['speaker']=='USER':
                            fr=u['frames']
                            valid=[b['state']['active_intent'] for b in fr if b['state']['active_intent']!='NONE']
                            if len(valid)==1:
                                t=valid[0]
                                if t not in seen and prev and prev!=t and len(fr)==1:
                                    pts[j,t].append((group+'_'+str(i),text,'\n'.join(hist),group,prev))
                                prev=t;seen.add(t)
                        hist.append(u['speaker']+': '+text)
        summary=[dict(intent=t,train=len(pts[0,t]),test=len(pts[1,t])) for t in sorted(set(k for _,k in pts))]
        save('sgd_counts',summary)
        pts={k:v for k,v in pts.items() if len(pts[0,k[1]])>=32 and len(pts[1,k[1]])>=12}
    return pts
def prepare(d):
    pts=source(d);rng=random.Random(1729)
    labels=sorted(set(k for _,k in pts));print(d,len(labels),flush=True)
    cap={'sgd':(96,48),'quail':(128,64),'mmlu':(12,32),'trace':(128,64)}[d]
    seen=set();accepted=collections.defaultdict(list);drops=collections.Counter()
    for j in (0,1):
        for name in labels:
            g=pts[j,name];rng.shuffle(g)
            for i,q,c,group,prev in g:
                if not norm(q):continue
                h=ids(T,q)
                if c:
                    if len(h)>96 or len(ids(B,q))>96:continue
                    # Preserve the end of dialogue history and beginning of QuAIL passage.
                    words=c.split()
                    if d=='sgd':words=words[::-1]
                    lo,hi=0,min(len(words),230)
                    while lo<hi:
                        mid=(lo+hi+1)//2
                        z=' '.join(words[:mid][::-1] if d=='sgd' else words[:mid])
                        if len(ids(T,z))+len(h)<=253 and len(ids(B,z))+len(ids(B,q))<=253:lo=mid
                        else:hi=mid-1
                    if not lo:continue
                    z=' '.join(words[:lo][::-1] if d=='sgd' else words[:lo])
                    toks=h+ids(T,z)+[1];cut=int(lo<len(words))
                else:
                    z='';toks=h[:511]+[1];cut=int(len(h)>511)
                mini=[101]+ids(B,q)+ids(B,z)
                bcut=int(len(mini)>255);mini=mini[:255]+[102]
                keys={measure(q+' '+c),digest(str(toks).encode()),digest(str(mini).encode())}
                if keys&seen:drops[j,name]+=1;continue
                seen.update(keys)
                r=dict(label=name,split=['support','eval'][j],id=i,group=group,prior=prev,
                    text_hash=measure(q+' '+c),t5_hash=digest(str(toks).encode()),mini_hash=digest(str(mini).encode()),nt=len(toks),nb=len(mini),
                    cut=cut,bcut=bcut,unk=toks.count(2),unk_b=mini.count(100),q=q,c=z,t=toks,b=mini,qt=len(h) if c else 0,qb=len(ids(B,q)) if c else 0)
                accepted[j,name].append(r)
                if len(accepted[j,name])>=cap[j]:break
    rows=[]
    for j in (0,1):
        count=min(len(accepted[j,t]) for t in labels)
        print(d,j,count,'drops',sum(v for (sp,_),v in drops.items() if sp==j),flush=True)
        if d!='sgd':assert count>=min(cap[j],8 if d=='mmlu' and not j else cap[j])
        assert count>0
        for t in labels:rows+=accepted[j,t][:count]
    assert not {r['group'] for r in rows if r['split']=='support'}&{r['group'] for r in rows if r['split']=='eval'} or d in ('sgd','trace')
    save(d+'_index',[{k:v for k,v in a.items() if k not in ['t','b','q','c']} for a in rows])
    (W/(d+'_rows.json')).write_text(json.dumps(rows,ensure_ascii=False))
if __name__=='__main__':
    for d in sys.argv[1:] or datasets:prepare(d)
