"""Verify released splits by range-reading only the relevant files of SEQ* archive."""
import subprocess,zipfile,os,hashlib
from pathlib import Path
Z=Path(os.environ['AGWORK'])/'ah'
url='https://drive.usercontent.google.com/download?id=1mTHRNf6rH6cr4wx_sIO0bpK7hCd3hRQ5&export=download&confirm=t'
def get(a,b):
    r=subprocess.check_output(['curl','--retry','3','-fsSL',url,'--range',f'{a}-{b-1}'])
    assert len(r)==b-a
    return r
n=467023022
import tempfile
with tempfile.TemporaryFile() as f:
    f.seek(n-131072);f.write(get(n-131072,n));f.flush()
    z=zipfile.ZipFile(f)
    for info in z.infolist():
        name=info.filename
        if name.startswith(('clinc150/', 'banking77/')) and name.split('/')[-1] in ['categories.json','label_dict.json','data_full.json','train.csv','test.csv']:
            a=info.header_offset;f.seek(a);f.write(get(a,min(n,a+info.compress_size+512)));f.flush()
            content=z.read(info)
            print(name,len(content),hashlib.sha256(content).hexdigest())
            (Z/('seq_'+name.replace('/','_'))).write_bytes(content)
import csv,json
for split in ('train','test'):
    with (Z/f'seq_banking77_{split}.csv').open(newline='') as f, (Z.parent/f'id_ext/bank_{split}.csv').open(newline='') as g:
        assert list(csv.reader(f))==list(csv.reader(g))
    assert json.loads((Z/'seq_clinc150_data_full.json').read_text())[split]==json.loads((Z.parent/'id_ext/clinc_source.json').read_text())[split]
assert json.loads((Z/'seq_banking77_categories.json').read_text())==json.loads(Path('../routing_benchmarks/categories.json').read_text())
assert (Z/'seq_clinc150_label_dict.json').read_bytes()==Path('clinc150_label_dict.json').read_bytes()
print('SEQ* labels and raw train/test rows verified.')
