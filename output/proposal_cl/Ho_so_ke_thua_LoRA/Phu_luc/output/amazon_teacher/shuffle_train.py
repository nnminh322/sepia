"""Post-hoc within-gold-label shuffle, holding the selected rows and their weights fixed."""
import json,hashlib,gc
from pathlib import Path
import numpy as np
from audit import HERE, DRAWS, SEEDS, LABELS, load, digest, design
from experiment_pair import runner, WORK, T5, mx, teacher_logits, evaluate, Tokenizer, write
OUT=HERE/'shuffle'

def mapping(d):
    result={'design':digest(HERE/'design.json'),'protocol':digest(HERE/'placebo.md'),'maps':{}}
    for draw in DRAWS:
        rows=d['rows'][draw]
        result['maps'][draw]={}
        for s in SEEDS:
            w=d['masks'][draw][str(s)]
            rng=np.random.default_rng(701000+int(draw[1:])*1000+s)
            donor=np.arange(128)
            for label in LABELS:
                idx=rng.permutation([i for i in range(128) if w[i] and rows[i]['gold']==label])
                assert len(idx)>1
                donor[idx]=np.roll(idx,1)
            assert sorted(donor)==list(range(128))
            for i,j in enumerate(donor):
                assert w[i]==w[j] and (i!=j)==bool(w[i]) and rows[i]['y']==rows[j]['y']
            result['maps'][draw][str(s)]=donor.tolist()
    return result

def main():
    d,refs=design()
    dest=OUT/'design.json'
    design_map=mapping(d)
    if dest.exists():assert load(dest)==design_map
    else:write(dest,design_map)
    path=WORK/'amazon-teacher-inputs.json'
    assert digest(path)==d['cache_hash']
    sets=load(path)
    tag=digest(dest)
    runner.HERE=OUT
    model=T5()
    assert model.names==load(HERE/'weights/modules.json')
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    labels={r['gold']:r['y'] for r in sets['D0']}
    yelp=model.old('yelp')
    for draw in DRAWS:
        rows=sets[draw]
        z=teacher_logits(model,yelp,rows)
        assert hashlib.sha256(z.tobytes()).hexdigest()==load(HERE/f'teachers/{draw}.json')['yelp']
        for s in SEEDS:
            w=d['masks'][draw][str(s)]
            donor=design_map['maps'][draw][str(s)]
            rec=runner.train(model,rows,z[donor],s,draw+'_shuffle',dict(weights=w),tag)
            student=mx.load(str(OUT/'weights'/(rec['name']+'.npz')))
            evaluate(model,(student['A'],student['B']),[('new',sets['holdout'])],tok,labels,OUT/'predictions'/(rec['name']+'.csv'),rec['sha256'])
            del student
            mx.clear_cache()
            gc.collect()
        print('complete',draw,flush=True)
    print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()
