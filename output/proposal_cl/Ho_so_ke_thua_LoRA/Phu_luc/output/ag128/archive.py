"""Keep a local copy of the student adapters and their layer order alongside the report."""
from pathlib import Path
import numpy as np
import hashlib,json,os,shutil
root=Path(__file__).resolve().parent
dest=root/'weights'
dest.mkdir(exist_ok=True)
(dest/'.gitignore').write_text('*.npz\n')
work=Path(os.environ['AGWORK'])
with np.load(work/'mnli-old.npz',allow_pickle=False) as f:
    names=sorted(k[:-2] for k in f.files if k.endswith('.A'))
assert len(names)==144
(dest/'modules.json').write_text(json.dumps(names,indent=1))
count=0
for task in ['rte','amazon','multirc']:
    for arm in list('ABCDEFG')+['C0']+(['H'] if task=='amazon' else []):
        name=f'{task}-7-{arm}'
        log=root/(name+'.json')
        if not log.exists():continue
        sha=json.loads(log.read_text())['sha256']
        path=work/(name+'.npz')
        saved=dest/path.name
        if not saved.exists():
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            shutil.copyfile(path,saved)
        with saved.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        with np.load(saved,allow_pickle=False) as data:
            assert data['A'].shape==(144,8,1024) and data['B'].shape==(144,1024,8)
            assert np.all(np.isfinite(data['A'])) and np.all(np.isfinite(data['B']))
            assert np.any(data['B'])
        count+=1
print('Verified local student adapters:',count)
