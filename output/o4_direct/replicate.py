"""Repeat the chosen sources with O4 seed 43 and rescore all 15 held-out Amazon 128-shot students."""
from sweep import H,AG,RUN,WORK,read,sha,digest,write,T5,Tokenizer,score,mx,torch,np
import json
from verify import csvrows
R43=RUN.parent.parent/'sigroute_t5l_long_order4_gainlora_s43'/'outputs'
AM=H.parent/'amazon_teacher'
OUT=H/'sensitivity'

def plan(d):
    assert (R43/'task_order.txt').read_text().strip().split(',')==d['order']
    out={'design':digest(H/'design.json'),'protocol':digest(H/'sensitivity.md'),'sources':{},'students':{}}
    for j,t in enumerate(d['order'][1:],1):
        choice=read(H/f'selection/{t}.json')
        assert choice['design']==out['design']
        s=choice['chosen']
        assert s in d['order'][:j]
        hashes={p:digest(R43/p) for p in d['old'][s]}
        assert hashes!=d['old'][s]
        scores={}
        for k,src in enumerate(d['order'][:j]):
            cal=csvrows(H/f'selection/{t}__{src}.csv')
            assert len(cal)==32
            scores[src]=(-sum(int(r['forced_em']) for r in cal),sum(float(r['nll']) for r in cal),k)
        fs=min(scores,key=scores.get)
        out['sources'][t]=dict(task=s,forced_task=fs,hashes=hashes)
        if fs!=s:
            fh={p:digest(R43/p) for p in d['old'][fs]}
            assert fh!=d['old'][fs]
            out['sources'][t]['forced_hashes']=fh
    am=read(AM/'design.json')
    assert am['amazon_train']==d['tasks']['amazon']['train_sha']
    for i in range(1,6):
        draw=f'D{i}'
        assert len(am['rows'][draw])==128
        for key in ('group','token_hash'):
            assert not {r[key] for r in am['rows'][draw]}.intersection(r[key] for r in d['tasks']['amazon']['rows'][128:])
        for seed in d['seeds']:
            name=f'{seed}-{draw}_none'
            record=read(AM/f'logs/{name}.json')
            assert record['design']==digest(AM/'design.json') and record['seed']==seed
            assert len(record['steps'])==32 and all(z['kd']==0 for z in record['steps'])
            assert record['sha256']==digest(AM/f'weights/{name}.npz')
            out['students'][name]=dict(sha256=record['sha256'],seed=seed,draw=draw)
    return out

def main():
    d=read(H/'design.json')
    p=plan(d)
    path=OUT/'design.json'
    if path.exists():assert read(path)==p
    else:write(path,p)
    tag=digest(path)
    assert digest(WORK/'o4-direct.json')==d['cache']
    sets=read(WORK/'o4-direct.json')
    model=T5()
    assert model.names==read(AM/'weights/modules.json')
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    def evaluate(t,name,params,weight_id):
        rows=sets[t]; labels={r['gold']:r['y'] for r in rows[:128]}
        score('sensitivity',t,name,range(128,len(rows)),params,weight_id,rows,labels,tok,model,tag)
    for t,entry in p['sources'].items():
        sources={entry['task']:entry['hashes']}
        if 'forced_hashes' in entry:sources[entry['forced_task']]=entry['forced_hashes']
        for source,hashes in sources.items():
            mats=[]
            for k in 'AB':
                file=next(key for key in hashes if key.endswith(k+'.pt'))
                a=torch.load(R43/file,weights_only=True,map_location='cpu')
                assert set(a)==set(model.names)
                mat=np.stack([a[key].float().numpy() for key in model.names])
                assert mat.shape==((144,8,1024) if k=='A' else (144,1024,8)) and np.isfinite(mat).all()
                mats.append(mx.array(mat))
            evaluate(t,source+'_s43',tuple(mats),sha(json.dumps(hashes,sort_keys=True)))
            mx.clear_cache()
    for name,entry in p['students'].items():
        a=mx.load(str(AM/f'weights/{name}.npz'))
        evaluate('amazon',name,(a['A'],a['B']),entry['sha256'])
        mx.clear_cache()
    print('STABILITY COMPLETE',flush=True)
if __name__=='__main__':main()
