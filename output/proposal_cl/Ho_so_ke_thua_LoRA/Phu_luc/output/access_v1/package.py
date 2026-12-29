"""Bundle only the experiment, dependencies from this checkout, and the PDF."""
from pathlib import Path
import zipfile,hashlib
root=Path(__file__).resolve().parents[2]
h=root/'output/access_v1'
keep=[p for p in h.iterdir() if p.is_file() and p.suffix in {'.sh','.tex','.py','.md','.csv','.npz','.sha256'}]
for name in ['output/ag128/t5mlx.py','output/ag128/requirements.txt','output/id_ext/encode.py','output/id_ext/common.py','src/__init__.py','src/sigroute/__init__.py','output/pdf/routing_access_appendix.pdf']:
    p=root/name
    if p.is_file():keep.append(p)
for sub in ['copula','signature','router']:
    keep.extend((root/'src/sigroute'/sub).glob('*.py'))
with zipfile.ZipFile(root/'output/routing_access_replication.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    manifest=[]
    for p in sorted(keep):
        name=p.relative_to(root).as_posix()
        z.write(p,name)
        manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name)
    z.writestr('SHA256SUMS','\n'.join(manifest)+'\n')
