"""Paired lexical routing diagnostic, using only Long_Sequence/train.json.
Measures dataset identification, not answer scores. Does not run T5 or SigRoute.
"""
import csv
import re
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'data'/'CL_Benchmark'/'Long_Sequence'
PAIRS=[
    ('cb','mnli','Decide whether the second sentence follows from the first, contradicts it or is neutral.'),
    ('imdb','sst2','Classify the sentiment of the text as Good or Bad.'),
    ('amazon','yelp','Choose the review sentiment from very negative, negative, neutral, positive or very positive.')
]
ALT={
    'cb':'What relation holds between the two statements?',
    'mnli':'Does sentence two follow from sentence one, conflict with it, or neither? Answer entailment, contradiction or neutral.',
    'imdb':'Does the film reviewer express a positive or negative opinion?',
    'sst2':'Is the opinion in this passage favorable or unfavorable?',
    'amazon':'Rate the online shopping review using one of these labels: very negative, negative, neutral, positive, very positive.',
    'yelp':'Rate the dining review using one of these labels: very negative, negative, neutral, positive, very positive.'
}
CONDITIONS=[
    ('original','original'),
    ('original','reworded'),
    ('original','shared'),
    ('shared','shared'),
    ('input','input'),
    ('short','short')
]


def inspect(left,right,common):
    def task(name):
        d=json.loads((DATA/name/'train.json').read_bytes())
        return d['Definition'][0].strip(),[row['input'] for row in d['Instances']],set(row['output'] for row in d['Instances'])
    a,b=task(left),task(right)
    assert a[2]==b[2]
    samples=a[1]+b[1]
    assert len(set(samples))==len(samples)
    # Stress test on the first 24 words after removing common field names.
    # Retain short samples so the evaluation set is unchanged.
    stripped=[re.sub(r'(?im)^(?:title|text|sentence [12]):\s*','',x) for x in samples]
    short=[' '.join(x.split()[:24]) for x in stripped]
    y=np.repeat([0,1],[len(a[1]),len(b[1])])
    versions={'original':(a[0],b[0]),'reworded':(ALT[left],ALT[right]),
              'shared':(common,common),'input':('','')}
    def lines(ids,ver):
        if ver=='short':
            return [short[i] for i in ids]
        return [versions[ver][y[i]]+'\n'+samples[i]+'\nOutput: ' for i in ids]
    results=[]
    for fold,(tr,ev) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(y,y)):
        for fit in ['original','shared','input','short']:
            vector=TfidfVectorizer()
            x=vector.fit_transform(lines(tr,fit))
            centers=normalize(np.stack([np.asarray(x[y[tr]==i].mean(axis=0)).ravel() for i in (0,1)]))
            for build,query in CONDITIONS:
                if fit!=build:
                    continue
                xx=vector.transform(lines(ev,query))
                pred=xx.dot(centers.T).argmax(1)
                for i,source in enumerate([left,right]):
                    mask=y[ev]==i
                    results.append(dict(pair=left+'-'+right,fold=fold,fit=fit,query=query,
                                        source=source,correct=int(np.sum(pred[mask]==i)),n=int(mask.sum())))
    return results


def main():
    all_rows=[]
    for left,right,common in PAIRS:
        rows=inspect(left,right,common)
        all_rows+=rows
        for fit,query in CONDITIONS:
            scores=[]
            for name in [left,right]:
                r=[row for row in rows if row['fit']==fit and row['query']==query and row['source']==name]
                scores.append(100*sum(k['correct'] for k in r)/sum(k['n'] for k in r))
            print(left,right,fit,query,*(round(t,2) for t in scores),'balanced',round(float(np.mean(scores)),2))
    with (HERE/'paired.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)


if __name__=='__main__':
    main()
