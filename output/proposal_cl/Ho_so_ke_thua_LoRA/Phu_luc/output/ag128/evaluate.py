"""Oracle expert evaluation. Score every allowed string, then independent greedy generation."""
from t5mlx import *
import argparse,csv,sys
sys.path.insert(0,str(DIR.parents[1]))
from src.sigroute.evaluation.metrics_text import normalize_answer
from tokenizers import Tokenizer

def outputs(model,p,rows,idx,labels,tok):
    x,_=data(rows,idx)
    f=model.factors(p)
    context=model.encode(x,f)
    cache={}
    forced=[]
    for label,tokens in labels.items():
        y=mx.broadcast_to(mx.array(tokens,dtype=mx.int32)[None,:],(len(idx),len(tokens)))
        logits=model.decode(context,shift(y),f,cache=cache)
        lp=mx.take_along_axis(logits,y[...,None],axis=-1)[...,0]-mx.logsumexp(logits,axis=-1)
        forced.append(lp.sum(axis=-1))
    forced=mx.stack(forced,axis=-1)
    mx.eval(forced)
    logprobs=np.array(forced)
    assert np.isfinite(logprobs).all()
    # Greedy decoding does not observe a target, label list or candidate scores.
    dec=np.zeros((len(idx),1),dtype='int32')
    done=np.zeros(len(idx),dtype=bool)
    for _ in range(12):
        nxt=np.array(model.decode(context,mx.array(dec),f,cache=cache)[:,-1].argmax(axis=-1)).astype('int32')
        nxt[done]=0
        dec=np.column_stack([dec,nxt])
        done|=nxt==1
        if done.all():break
    options=list(labels)
    allowed={normalize_answer(s) for s in options}
    pred=tok.decode_batch(dec[:,1:].tolist(),skip_special_tokens=True)
    for n,i in enumerate(idx):
        row=rows[i]
        g=row['gold']
        yy=options.index(g)
        pp=options[int(logprobs[n].argmax())]
        a=normalize_answer(pred[n])
        yield dict(index=row['index'],group=row['group'],truncated=row['truncated'],gold=g,pred=a,
                   em=int(a==normalize_answer(g)),invalid=int(a not in allowed),unfinished=int(not done[n]),
                   forced=pp,forced_em=int(pp==g),nll=float(-logprobs[n,yy]/len(labels[g])),
                   gold_logp=float(logprobs[n,yy]))

def evaluate(model,t,arm,seed,tok):
    key=f'{t}-{seed}-{arm}'
    path=WORK/(key+'.npz')
    log=json.loads((DIR/(key+'.json')).read_text())
    assert len(log['steps'])==32
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==log['sha256']
    a=mx.load(str(path))
    p=a['A'],a['B']
    rows=read_task(t)['rows']
    labels={r['gold']:r['y'] for r in rows[:128]}
    assert all(labels[r['gold']]==r['y'] for r in rows)
    target=DIR/(key+'.csv')
    if target.exists():
        with target.open() as fh:prior=list(csv.DictReader(fh))
        if len(prior)==192 and {r['sha256'] for r in prior}=={log['sha256']}:return
    out=[]
    start=time.time()
    for idx in chunks(rows,range(128,320),batch=12):
        out.extend(dict(task=t,arm=arm,seed=seed,sha256=log['sha256'],**r) for r in outputs(model,p,rows,idx,labels,tok))
    assert len(out)==192
    with target.with_suffix('.part').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,list(out[0]))
        writer.writeheader()
        writer.writerows(sorted(out,key=lambda r:r['index']))
    target.with_suffix('.part').replace(target)
    print(key,len(out),{k:round(float(np.mean([r[k] for r in out])),5) for k in ['em','nll','invalid','forced_em','unfinished']},round(time.time()-start,2),flush=True)
    mx.clear_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tasks',nargs='+',default=TASKS)
    ap.add_argument('--arms',default='ABCDEFG')
    ap.add_argument('--seed',type=int,default=7)
    args=ap.parse_args()
    model=T5()
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    for task in args.tasks:
        for a in (['C0'] if args.arms=='C0' else args.arms):evaluate(model,task,a,args.seed,tok)
