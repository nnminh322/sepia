"""Run a saved one-LoRA bundle on token IDs, or pass a target prompt to the CLI."""
import argparse, os, sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
os.environ.setdefault('AGWORK',str(Path.home()/'Library/Caches/sepia-ag128'))
sys.path.insert(0,str(HERE.parent/'ag128'))
from t5mlx import mx,T5,chunks,shift,WORK

class Predictor:
    def __init__(self, model, path, linear=False):
        self.linear=linear
        self.model=model
        with np.load(path,allow_pickle=False) as f:
            self.order=f['order'].tolist()
            self.seed=int(f['seed'])
            self.design=f['design'].item()
            self.params=tuple(mx.array(f[k]) for k in 'AB')
            self.code={t:json.loads(f[t+'_code'].item()) for t in self.order}
            self.head={t:f[t+'_W'] for t in self.order[1:]}
            assert set(f.files)=={'seed','design','backbone','A','B','order'} | {t+'_code' for t in self.order} | {t+'_W' for t in self.order[1:]}
            if linear:
                with np.load(path.with_name(f'{self.seed}-linear.npz'),allow_pickle=False) as external:
                    assert self.design==external['design'].item() and self.seed==int(external['seed'])
                    self.head={t:external[t] for t in self.order[1:]}
            for t,w in self.head.items():
                assert w.shape==(1025,len(self.code[t])) and np.isfinite(w).all()

    def evaluate(self, task, ids):
        """Return predicted label indices and frozen activations in input order."""
        codes=self.code[task]
        model=self.model
        factors=model.factors(self.params)
        rows=[{'ids':tokens} for tokens in ids]
        h=np.empty((len(ids),1024),np.float32)
        z=np.zeros((len(ids),len(codes)),np.float32)
        for ix in chunks(rows,range(len(ids)),24):
            size=len(ix)
            width=(max(len(ids[i]) for i in ix)+7)//8*8
            tokens=np.zeros((size,width),np.int32)
            for j,i in enumerate(ix):
                tokens[j,:len(ids[i])]=ids[i]
            context=model.encode(mx.array(tokens),factors)
            encoder,mask=context
            cache={}
            first=model.stack('decoder',mx.zeros((size,1),dtype=mx.int32),mask,encoder,factors,False,cache)
            h[ix]=np.array(first[:,0].astype(mx.float32))
            if self.linear and task in self.head:
                continue
            scores=[]
            for seq in codes.values():
                label=mx.broadcast_to(mx.array(seq,dtype=mx.int32),(size,len(seq)))
                raw=model.decode(context,shift(label),factors,cache=cache)
                lp=mx.take_along_axis(raw,label[...,None],axis=-1)[...,0]-mx.logsumexp(raw,axis=-1)
                scores.append(mx.sum(lp,axis=1))
            z[ix]=np.array(mx.stack(scores,axis=1))
        raw=z.astype(float)
        if task in self.head:
            w=self.head[task]
            raw+=h.astype(float)@w[:-1]
            raw+=w[-1]
        return raw.argmax(axis=1),dict(h=h,z=z)

if __name__=='__main__':
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description='Use the same input template as training, including the Output suffix.')
    parser.add_argument('task')
    parser.add_argument('prompt',nargs='+')
    parser.add_argument('--seed',choices=[7,27,47],type=int,default=7)
    parser.add_argument('--linear',action='store_true',help='Use the independent linear head and skip label scoring after MNLI.')
    args=parser.parse_args()
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    tok.enable_truncation(max_length=512)
    system=Predictor(T5(), HERE/'models'/f'{args.seed}.npz',linear=args.linear)
    if args.task not in system.code:
        parser.error('Choose one of '+', '.join(system.order))
    pred,_=system.evaluate(args.task,[tok.encode(x).ids for x in args.prompt])
    for q in pred:
        print(list(system.code[args.task])[q])
