"""Verify this snapshot. --recompute uses a temporary copy and does not change the archived results."""
from pathlib import Path
import csv,hashlib,shutil,sys,tempfile,subprocess,os
base=Path(__file__).resolve().parent
t4=base/'Phu_luc/output/proposal_cl/transfer4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(value,detail):
    if not value:raise RuntimeError(detail)
def verify():
    with (base/'danh_muc_sha256.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        p=base/r['file']
        require(p.is_file() and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],str(p))
    print('Đã kiểm tra',len(rows),'tệp theo SHA-256.',flush=True)
def recompute():
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)/'transfer4'
        shutil.copytree(t4,tmp)
        for code in ['analysis.py','report.py','supplement.py']:
            subprocess.run([sys.executable,code],cwd=tmp,check=True,env=env)
        targets=['results.csv','per_run.csv','deltas.csv','paired.csv','probe.csv','probe_deltas.csv','fewshot.csv','tables.md','probe.md','figure_data.json']
        for file in targets:
            old=t4/file;new=tmp/file
            if sha(old)!=sha(new):
                if old.suffix!='.csv':raise RuntimeError('Sai khác trong '+file)
                with old.open(newline='') as a, new.open(newline='') as b:
                    a=list(csv.reader(a));b=list(csv.reader(b))
                require(len(a)==len(b),file)
                for i,(l,r) in enumerate(zip(a,b)):
                    require(len(l)==len(r),file)
                    for x,y in zip(l,r):
                        if x!=y:require(abs(float(x)-float(y))<1e-9,(file,i,x,y))
        print('Tái tính khớp 10 tệp kết quả. Bản lưu không thay đổi.')
if __name__=='__main__':
    verify()
    if '--recompute' in sys.argv:recompute()
