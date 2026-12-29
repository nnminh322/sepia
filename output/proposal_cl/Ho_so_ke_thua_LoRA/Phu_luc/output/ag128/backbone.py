"""Fetch the pinned original backbone. Reuse validated files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, hashlib, subprocess, shutil
dest=Path(os.environ['AGWORK'])/'t5'
dest.mkdir(exist_ok=True,parents=True)
url='https://huggingface.co/google-t5/t5-large/resolve/150ebc2c4b72291e770f58e6057481c8d2ed331a/'
for f in ('config.json','spiece.model','tokenizer.json'):
    p=dest/f
    if not p.exists(): subprocess.run(['curl','--retry','3','-fsSL',url+f,'-o',str(p)],check=True)
N=2950736730
part=32*1024*1024
name='model.safetensors'
out=dest/name
def get(i):
    p=dest/f'part-{i}'
    end=min(i+part,N)
    if not p.exists() or p.stat().st_size!=end-i:
        subprocess.run(['curl','--retry','3','-fsSL','--max-time','180','-r',f'{i}-{end-1}',url+name,'-o',str(p)],check=True)
    assert p.stat().st_size==end-i
    return p
if not out.exists():
    tmp=dest/'assembling'
    with ThreadPoolExecutor(max_workers=6) as pool, tmp.open('wb') as d:
        for j,p in enumerate(pool.map(get,range(0,N,part))):
            with p.open('rb') as src:shutil.copyfileobj(src,d)
            if j%10==0: print(j,flush=True)
    with tmp.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32'
    tmp.replace(out)
    for i in range(0,N,part):(dest/f'part-{i}').unlink()
print(out)
