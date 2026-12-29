from core import *
def run():
    out=[]
    for b in ('t5','mini'):
        for alpha in (1.,.1):
            rows=[r for r in fetch(b+'_risk') if float(r['alpha'])==alpha]
            assert len(rows)==400
            x=np.array([int(r['sup_risk']) for r in rows])
            stats={k:np.mean([float(r[k]) for r in rows]) for k in rows[0] if k.startswith(('sup_','test_'))}
            row=dict(model=b,alpha=alpha,n=len(x),no_loss=100*np.mean(x==0),few_loss=100*np.mean(x<=2),median=np.median(x),**stats)
            out.append(row)
            print(b,alpha,*np.round(list(row.values())[2:],3))
    write('risk_summary',out)
if __name__=='__main__':run()
