from pathlib import Path
import hashlib,zipfile
v=Path(__file__).resolve().parent
root=v.parents[1]
old=v.parent/'routing_access_v2.zip'
new=v.parent/'routing_access_v3.zip'
with zipfile.ZipFile(old) as upstream,zipfile.ZipFile(new,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    manifest=[]
    def put(path,content):
        archive.writestr(path,content)
        manifest.append(hashlib.sha256(content).hexdigest()+'  '+path)
    for path in upstream.namelist():
        if path=='SHA256SUMS' or path.endswith('.pdf'):continue
        assert (root/path).read_bytes()==upstream.read(path)
        put(path,upstream.read(path))
    for p in sorted(v.iterdir()):
        if p.suffix in {'.py','.md','.csv','.npz','.sh','.json','.tex'}:put(p.relative_to(root).as_posix(),p.read_bytes())
    archive.writestr('SHA256SUMS','\n'.join(manifest)+'\n')
with zipfile.ZipFile(new) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode().splitlines():
        sig,name=line.split('  ')
        assert hashlib.sha256(z.read(name)).hexdigest()==sig
    print(new,len(z.namelist()))
