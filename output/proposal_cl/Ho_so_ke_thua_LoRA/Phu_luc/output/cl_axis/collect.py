from pathlib import Path
import os,sys,json,numpy as np,time,hashlib
HERE=Path(__file__).resolve().parent
SEQ=HERE.parent/'o4_sequential'
sys.path.insert(0,str(SEQ))
from inference import Predictor,T5,WORK,mx
D=WORK/'cl_axis'
D.mkdir(exist_ok=True)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    plan=json.loads((HERE.parent/'o4_direct/design.json').read_text())
    assert sha(WORK/'o4-direct.json')==plan['cache']
    source=json.loads((WORK/'o4-direct.json').read_text())
    model=T5();start=time.time()
    for seed in [7,27,47]:
        path=SEQ/'models'/f'{seed}.npz'
        system=Predictor(model,path)
        with np.load(HERE.parent/'o4_direct/weights'/f'{seed}-mnli.npz') as orig:
            for f,v in zip('AB',system.params):np.testing.assert_array_equal(np.asarray(v),orig[f])
        for t in system.order[1:]:
            rows=source[t][:128]
            key=D/f'{seed}_{t}.npz'
            if key.is_file():
                with np.load(key) as f:assert f['sha']==sha(path) and f['src']==sha(__file__)
                continue
            assert all(r['index']==s['index'] and r['group']==s['group'] and r['gold']==s['gold'] for r,s in zip(rows,plan['tasks'][t]['rows']))
            _,feat=system.evaluate(t,[r['ids'] for r in rows])
            assert feat['h'].shape==(128,1024) and all(np.isfinite(v).all() for v in feat.values())
            np.savez(key,sha=sha(path),src=sha(__file__),idx=[r['index'] for r in rows],labels=list(system.code[t]),**feat)
            print(seed,t,round(time.time()-start,2),flush=True)
            mx.clear_cache()
if __name__=='__main__':main()
