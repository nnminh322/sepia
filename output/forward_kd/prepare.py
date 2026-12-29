"""Frozen prefix for the tiny BERT check. All examples come from train.json.
Supply a local copy of google/bert_uncased_L-2_H-128_A-2 and a scratch file.
"""
import argparse, json, os
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import BertForMaskedLM,BertTokenizerFast

ROOT=Path(__file__).resolve().parents[2]/'data'/'CL_Benchmark'/'Long_Sequence'
TASKS=['imdb','sst2','amazon','yelp','boolq','rte','wic','qqp']
POS={'Good','positive','very positive','True','entailment','yes'}
NEG={'Bad','negative','very negative','False','contradiction','no'}
SOURCE='google/bert_uncased_L-2_H-128_A-2'
REV='30b0a37ccaaa32f332884b96992754e246e48c5f'


def examples(task):
    rows=json.loads((ROOT/task/'train.json').read_bytes())['Instances']
    seen={}
    for r in rows:
        label=r['output']
        if label=='neutral':
            continue
        assert label in POS | NEG
        k=r['input'].strip()
        if k not in seen:
            seen[k]=int(label in POS)
    return list(seen),torch.tensor(list(seen.values()))


SCHEMAS={
    'agnews':(['World','Sports','Business','Science or Technology'],
              ['world','sports','business','technology'],'Topic : [MASK] .'),
    'yahoo':(['Politics & Government','Sports','Business & Finance','Computers & Internet'],
              ['world','sports','business','technology'],'Topic : [MASK] .'),
    'amazon':(['very negative','negative','neutral','positive','very positive'],
               ['terrible','bad','neutral','good','great'],'It was [MASK] .'),
    'dbpedia':(['Album','Animal','Artist','Athlete','Building','Company',
                'Educational Institution','Film','Mean of Transportation','Natural Place',
                'Office Holder','Plant','Village','Written Work'],
               ['album','animal','artist','athlete','building','company','school','film',
                'transport','nature','politician','plant','village','book'],'Type : [MASK] .'),
    'mnli':(['contradiction','neutral','entailment'],['no','maybe','yes'],'Answer : [MASK] .')
}
SCHEMAS['yelp']=SCHEMAS['amazon']


def multiclass_examples(task):
    labels,_,_=SCHEMAS[task]
    rows=json.loads((ROOT/task/'train.json').read_bytes())['Instances']
    seen={}
    for r in rows:
        if r['output'] in labels:
            seen.setdefault(r['input'].strip(),labels.index(r['output']))
    return list(seen),torch.tensor(list(seen.values()))


@torch.no_grad()
def run(folder,cache,multiclass=False):
    torch.set_num_threads(4)
    m=BertForMaskedLM.from_pretrained(folder,local_files_only=True).eval()
    tok=BertTokenizerFast(vocab_file=str(Path(folder)/'vocab.txt'))
    table={}
    seen=set()
    for task in (SCHEMAS if multiclass else TASKS):
        inputs,y=multiclass_examples(task) if multiclass else examples(task)
        # Deduplicate literal input text between domains.
        ix=[i for i,k in enumerate(inputs) if k not in seen]
        seen.update(inputs)
        inputs=[inputs[i] for i in ix]
        y=y[ix]
        sentiment=task in TASKS[:4]
        verbal=['bad','good'] if sentiment else ['no','yes']
        suffix='It was [MASK] .' if sentiment else 'Answer : [MASK] .'
        if multiclass:
            _,verbal,suffix=SCHEMAS[task]
        ids=torch.tensor(tok.convert_tokens_to_ids(verbal))
        assert len(ids.unique())==len(verbal) and not (ids==tok.unk_token_id).any()
        tail=tok.encode(suffix,add_special_tokens=False)+[tok.sep_token_id]
        hs=[]
        for start in range(0,len(inputs),96):
            raw=tok(inputs[start:start+96],add_special_tokens=False,truncation=True,
                    max_length=64-1-len(tail))['input_ids']
            seqs=[[tok.cls_token_id]+[i if i!=tok.mask_token_id else tok.unk_token_id for i in rr]+tail for rr in raw]
            x=torch.tensor([i+[tok.pad_token_id]*(64-len(i)) for i in seqs])
            valid=(x!=tok.pad_token_id).long()
            positions=x.eq(tok.mask_token_id).long().argmax(1)
            row=torch.arange(x.shape[0])
            # Frozen BERT prefix ends at attention output, before the last FFN.
            states=[]
            layer=m.bert.encoder.layer[-1]
            hook=layer.attention.register_forward_hook(lambda mod,args,res: states.append(res[0][row,positions].clone()))
            hidden=m.bert(x,attention_mask=valid).last_hidden_state
            hook.remove()
            hs.append(states[0])
            if start==0:
                # Check mask-only suffix against the full block.
                reproduced=layer.output(layer.intermediate(hs[-1]),hs[-1])
                assert torch.allclose(hidden[row,positions],reproduced,atol=2e-5,rtol=2e-5)
        decoder=m.cls.predictions.decoder
        table[task]=(torch.cat(hs),y,decoder.weight[ids].clone(),decoder.bias[ids].clone())
        print(task,len(y),torch.bincount(y).tolist(),flush=True)
    weights={k:v for k,v in m.state_dict().items() if k.startswith(('bert.encoder.layer.1.intermediate.',
                  'bert.encoder.layer.1.output.','cls.predictions.transform.'))}
    torch.save((weights,table),cache)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bert_folder')
    p.add_argument('scratch')
    p.add_argument('--multiclass',action='store_true')
    args=p.parse_args()
    run(args.bert_folder,args.scratch,args.multiclass)
