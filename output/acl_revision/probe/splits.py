"""Check available archived runs for evidence of model selection and dataset identity."""
from features import *
def run():
    rows=[]
    for seed in [7,43]:
        for order in [3,4]:
            root=d.RUN.parents[1]/f'sigroute_t5l_long_order{order}_gainlora_s{seed}/outputs'
            tasks=(root/'task_order.txt').read_text().strip().split(',')
            assert set(tasks)==set(ORDER)
            for j,t in enumerate(tasks,1):
                sub=root/f'{j}-{t}'
                log=(sub/'train.log').read_text()
                sizes=re.findall(r'train examples: (\d+), dev examples: (\d+)',log)
                best=re.findall(r'restored best-dev expert \(metric=([.\d]+)\)',log)
                tr=d.split(t,'train')['Instances']
                test=d.split(t,'test')['Instances']
                p=sub/'predict_predictions.jsonl'
                data=d.DATA/t
                matches=''
                if p.exists():
                    with p.open() as f:
                        labels=[r['label'] for r in map(json.loads,f) if r['Dataset']==t]
                    matches=int(labels==[r['output'] for r in test])
                rows.append(dict(order=order,seed=seed,stage=j,task=t,best_dev_restored=int(bool(best)),
                          logged_best=best[-1] if best else '',n_dev_in_log=sizes[-1][1] if sizes else '',
                          n_test_local=len(test),sizes_match=int(bool(sizes) and tuple(map(int,sizes[-1]))==(len(tr),len(test))),
                          local_dev_sha=sha(data/'dev.json'),local_test_sha=sha(data/'test.json'),
                          prediction_label_order_matches=matches,log_sha=sha(sub/'train.log')))
    save(H/'splits.csv',rows)
    print('logs',len(rows),'dev restored',sum(r['best_dev_restored'] for r in rows),'n match',sum(r['sizes_match'] for r in rows),
          'same hash',sum(r['local_dev_sha']==r['local_test_sha'] for r in rows),
          'labels same',sum(r['prediction_label_order_matches']==1 for r in rows),'present',sum(r['prediction_label_order_matches']!='' for r in rows))
if __name__=='__main__':run()
