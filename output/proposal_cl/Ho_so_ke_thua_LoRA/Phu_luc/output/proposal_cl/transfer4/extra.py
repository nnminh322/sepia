"""Secondary crossed controls. Fit the *same* head on the backbone and on shuffled-source states."""
from engine import *
from heads import build
def main():
    m=T5()
    start=time.time()
    for kind in ['base','shuffle']:
        for t in SRC:
            for s in SEEDS:
                path=P/'pred'/f'direct-{t}-{s}-{kind}.npz'
                testh=Z/f'{kind}-testh-{t}-{s}.npy'
                if path.exists() and testh.exists():continue
                if s==SEEDS[-1] and kind=='base':
                    import shutil
                    for file,ending in [(path,f'{s}-{kind}.npz'),(testh,f'{s}.npy')]+[(Z/f'base-features-{t}-{s}-{i}.npz',f'{s}-{i}.npz') for i in DRAWS]:
                        shutil.copyfile(str(file).replace(ending,ending.replace(str(s),str(SEEDS[0]))),file)
                    continue
                p=source(t,s,kind) if kind!='base' else None
                test=evaluate(m,p,t,datasets[t][128:],True)
                for i in DRAWS:
                    z=evaluate(m,p,t,trainset[t][i],True)
                    atomic_npz(Z/f'{kind}-features-{t}-{s}-{i}.npz',**z)
                h=test.pop('h')
                if kind=='shuffle':
                    with np.load(path) as old:
                        for k,v in test.items():np.testing.assert_array_equal(old[k],v)
                else:atomic_npz(path,**test)
                np.save(testh,h)
                print('EXTRA',t,s,kind,round(time.time()-start,1))
                mx.clear_cache()
        build(kind)
if __name__=='__main__':main()
