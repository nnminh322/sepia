"""Measure paired changes of decoded EM from complete adjacent prediction files."""
from pathlib import Path
import csv, json, argparse, sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.sigroute.evaluation.metrics_text import normalize_answer

# Human-specified diagnostic for IMDb after adding Amazon. Neutral has no binary
# counterpart. No predictions are changed when computing the actual EM columns.
POLARITY={"positive":"good","very positive":"good","negative":"bad","very negative":"bad"}
def schema(task):
    train=json.loads((ROOT/'data/CL_Benchmark/Long_Sequence'/task/'train.json').read_bytes())['Instances']
    return {normalize_answer(q['output']) for q in train}

def read(run):
    examples=[]
    task_paths=sorted(run.glob('[0-9]*-*'),key=lambda p:int(p.name.split('-')[0]))
    vocab={}
    prev={}
    rows=[]
    for idx,path in enumerate(task_paths,1):
        stage,new=path.name.split('-',1)
        assert int(stage)==idx
        if not (path/'predict_predictions.jsonl').exists():
            print('No paired outputs from',path)
            break
        vocab[new]=schema(new)
        meta=json.loads((path/'all_results.json').read_bytes())
        with np.load(path/'saved_weights/tbdpen_stats.npz',allow_pickle=False) as state:
            assert state['router_mode'].item()=='copula' and state['copula_rank'].item()==8 and state['K'].item()==5
            seed=int(state['partition_seed'])
        now={}
        with (path/'predict_predictions.jsonl').open() as f:
            for line in f:
                q=json.loads(line)
                now.setdefault(q['Dataset'],[]).append((normalize_answer(q['label']), normalize_answer(q['prediction'])))
        assert set(now)==set(prev)|{new}
        for task,data in now.items():
            expected=[normalize_answer(q['output']) for q in json.loads((ROOT/'data/CL_Benchmark/Long_Sequence'/task/'test.json').read_bytes())['Instances']]
            assert [y for y,p in data]==expected, (task,idx)
            assert set(expected)-vocab[task] <= ({''} if task=='mnli' else set())
            score=sum(y==p for y,p in data)*100/len(data)
            assert abs(score-meta['predict_exact_match_for_'+task])<.000051
            if task==new: continue
            before=prev[task]
            assert len(data)==len(before)
            lost=sum(y==p and y!=q for (y,p),(_,q) in zip(before,data))
            gained=sum(y!=p and y==q for (y,p),(_,q) in zip(before,data))
            change=sum(p!=q for (y,p),(_,q) in zip(before,data))
            assert all(y in vocab[task] or (y==p)==(y==q) for (y,p),(_,q) in zip(before,data))
            outside=sum(y==p and y!=q and q not in vocab[task] for (y,p),(_,q) in zip(before,data))
            into_new=sum(y==p and y!=q and q not in vocab[task] and q in vocab[new]
                         for (y,p),(_,q) in zip(before,data))
            corrected=sum(y!=p and y==q and p not in vocab[task] for (y,p),(_,q) in zip(before,data))
            if new=='amazon' and task in ('imdb','yelp'):
                for index,((y,p),(_,q)) in enumerate(zip(before,data)):
                    if p==q: continue
                    examples.append(dict(run=run.parent.name,seed=seed,stage=idx,task=task,
                                       test_index=index,gold=y,before=p,after=q,lost=int(y==p),
                                       gained=int(y==q),binary_diagnostic=POLARITY.get(q,'') if task=='imdb' else ''))
            rows.append(dict(run=run.parent.name,partition_seed=seed,stage=idx,added=new,evaluated=task,
                             n=len(data),changed=change,lost=lost,gained=gained,net=gained-lost,
                             lost_outside=outside,lost_outside_in_added=into_new,gained_from_outside=corrected,
                             same_schema=int(vocab[task]==vocab[new])))
        prev=now
    return rows,examples

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',type=Path)
    args=ap.parse_args()
    allrows=[]
    examples=[]
    for run in sorted(args.runs.glob('sigroute_t5l_long_order[34]_gainlora_s*/outputs')):
        rows,changed=read(run)
        examples+=changed
        print(run.parent.name, len(rows),sum(r['lost'] for r in rows),sum(r['gained'] for r in rows))
        allrows+=rows
    with (HERE/'stages.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)

    with (HERE/'amazon.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
