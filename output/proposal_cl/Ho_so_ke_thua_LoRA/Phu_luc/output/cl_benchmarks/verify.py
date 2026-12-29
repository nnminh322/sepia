"""Check SAPT file identity and orders, and measure a training-prefix baseline at every step."""
import ast,csv,hashlib,json,os,re,sys
from pathlib import Path
from urllib.request import urlopen
out=Path(__file__).resolve().parent
repo=out.parents[1]
sys.path.insert(0,str(out.parent/'sigroute'))
from check_prompts import render,key
root=repo/'data/CL_Benchmark'
old=Path(os.getenv('OLD_SEPIA',Path.home()/'Desktop/sepia'))
tree='52a52b920324c656bdb6dac08e43dc600ba22f21'
def blob(b):return hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()
def write(fn,rows):
    with (out/fn).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(fn,url):
    p=Path(os.getenv('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))/'cl_check'/fn
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(urlopen(url,timeout=25).read())
    return p.read_bytes()
catalog=json.loads(get('tree.json',f'https://api.github.com/repos/circle-hit/SAPT/git/trees/{tree}?recursive=1'))
assert not catalog['truncated'] and catalog['sha']==tree
ids={r['path']:r['sha'] for r in catalog['tree']}
files=[];stages=[];matches=[]
for path in sorted(root.glob('*/*/*.json')):
    rel=path.relative_to(repo/'data')
    h=blob(path.read_bytes())
    assert h==ids[str(rel)]
    earlier=old/rel
    files.append(dict(file=str(rel),git_blob=h,archive_match=blob(earlier.read_bytes())==h if earlier.exists() else 'unknown'))
assert len(files)==105
print('SAPT matches',len(files),'matches earlier copy',sum(a['archive_match']==True for a in files))
write('files.csv',files)
s=(repo/'scripts/run_t5_sepia_cl.sh').read_text()
cfg=re.findall(r'TASK_ORDER=\(([^)]+)\)',s)
assert len(cfg)==4
for suite,short,idx,public in [('SuperNI','superni',[1,2],[1,2]),('Long_Sequence','long',[3,4],[4,5])]:
    fn=f'gen_script_{short}_t5.py'
    code=get(fn,f'https://raw.githubusercontent.com/circle-hit/SAPT/{tree}/{fn}')
    assert blob(code)==ids[fn]
    seqs=[ast.literal_eval(a.value) for a in ast.walk(ast.parse(code)) if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='all_tasks' for t in a.targets) and isinstance(a.value,ast.List)]
    assert len(seqs)==2
    for local in idx:
        order=cfg[local-1].split()
        upstream=public[seqs.index(order)]
        assert len(set(order))==len(order)==15
        bank={};fallback=None
        for i,t in enumerate(order):
            path=root/suite/t
            c=repo/'data/t5_configs'/f'gen_script_{short}_order{local}_t5_configs'/t
            for name in ('train','dev','test'):
                names=[a['dataset name'] for a in json.loads((c/f'{name}_tasks.json').read_bytes())[suite]]
                assert names==(order[:i+1] if name=='test' else [t]),(suite,t,name,names)
            train=json.loads((path/'train.json').read_bytes())
            if train['Definition']:
                keys={key(render(suite,train,x)) for x in train['Instances']}
                assert len(keys)==1
                k=next(iter(keys));assert k not in bank;bank[k]=t
            else:
                assert fallback is None
                fallback=t
            n=wrong=0
            for u in order[:i+1]:
                p=root/suite/u
                test=(p/'test.json').read_bytes()
                assert (p/'dev.json').read_bytes()==test
                rows=json.loads(test)
                n+=len(rows['Instances'])
                wrong+=sum(bank.get(key(render(suite,rows,x)),fallback)!=u for x in rows['Instances'])
            stages.append(dict(suite=suite,local_order=local,sapt_script=upstream,step=i+1,task=t,n=n,errors=wrong))
        print(suite,local,upstream,n,wrong)
        if suite=='Long_Sequence':
            for seed in [7,43]:
                run=old/'logs_and_outputs'/f'sigroute_t5l_long_order{local}_gainlora_s{seed}'/'outputs'
                for i,t in enumerate(order):
                    path=run/f'{i+1}-{t}'
                    log=path/'train.log'
                    if not log.is_file():continue
                    log=log.read_text(errors='replace')
                    dev=len(json.loads((root/suite/t/'dev.json').read_bytes())['Instances'])
                    matches.append(dict(order=local,seed=seed,task=t,dev_size_match=('dev examples: '+str(dev)+'\n') in log,restored='restored best-dev expert' in log,results=(path/'all_results.json').is_file()))
write('steps.csv',stages)
if matches:
    write('logs.csv',matches)
    print('archive logs',len(matches),{k:sum(r[k] for r in matches) for k in ['dev_size_match','restored','results']})
