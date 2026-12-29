"""Diagnostics for weighting and coverage in the length-sorted minibatches."""
from summarize import *
import os

def main():
    d=design()
    rows=js(Path(os.environ['AGWORK'])/'amazon.json')['rows'][:128]
    out=[]
    for s in SEEDS:
        for a in GRID:
            x=js('logs/'+str(s)+'-'+a+'.json')
            w=d['masks'][str(s)][a]['weights']
            length=[len(q['ids']) for q in rows]
            chosen=[i for i,v in enumerate(w) if v>0]
            held=[i for i,v in enumerate(w) if v==0]
            steps=x['steps']
            # The same batches are reshuffled in epoch 2. Use only one copy for dispersion.
            mass=[r['weight_sum'] for r in steps[:16]]
            out.append(dict(seed=s,arm=a,n=len(chosen),
                     mean_length=round(avg(length[i] for i in chosen),2) if chosen else '',
                     mean_length_omitted=round(avg(length[i] for i in held),2) if held else '',
                     weighted_length=round(sum(v*l for v,l in zip(w,length))/sum(w),2) if chosen else '',
                     mean_label_support=round(avg(float(q['kappa']) for i,q in enumerate(read('scores_train.csv')) if w[i]),6) if chosen else '',
                     steps_without_kd=sum(z['active']==0 for z in steps),peak_share=fmt(max(mass)/sum(mass)) if chosen else 0,
                     total_weight=round(sum(mass),10),kd_term=fmt(avg(r['kd'] for r in steps)),clip_count=sum(r['grad']>1 for r in steps)))
    save('batches.csv',out)
if __name__=='__main__':main()
