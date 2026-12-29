"""MSA kem vi it diem hay vi khong co tin hieu? Bootstrap theo diem, va chi dung diem thuoc task dich."""
import sys,numpy as np
D=sys.argv[1];Z={s:np.load(f'{D}/m_{s}.npz') for s in('27','47')};tk=Z['27']['task'];O=list(dict.fromkeys(tk));n=len(O)
for g in('g1','g2'):
    A=np.zeros((n,n,len(tk)))
    for i,a in enumerate(O):
        for j,b in enumerate(O):
            l=np.linalg.eigvals(np.linalg.solve(Z['47'][f'{b}|{g}'],Z['27'][f'{a}|{g}'])).real;A[i,j]=np.sqrt(np.clip(l.min(1)/l.max(1),0,1))
    I=np.eye(n,dtype=bool);d=A[I].mean(0)-A[~I].mean(0);rng=np.random.default_rng(0);b=[rng.choice(d,len(d)).mean() for _ in range(5000)]
    own=np.mean([A[i,i,tk==O[i]].mean()-np.mean([A[k,i,tk==O[i]].mean() for k in range(n) if k!=i]) for i in range(n)])
    print(g,f'cung task tru khac task {d.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}], do lech giua cac diem {A.std(2).mean():.2f}; chi diem cua task dich {own:+.4f}')
