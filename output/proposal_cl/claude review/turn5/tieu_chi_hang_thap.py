"""Áp bất đẳng thức Eckart-Young (phần dư theo trọng số) lên LoRA thật của repo.
Mỗi ô: năng lượng còn lại sau khi học thêm hạng k, chia cho ||D_t||^2, trung bình 144 module.
doc_lap: xấp xỉ D_t từ 0. phan_du: xấp xỉ D_t - a*D_s, a=1 hoặc a tối ưu theo Frobenius."""
import numpy as np, itertools, sys
W=sys.argv[1]
def load(t,s):
    z=np.load(f'{W}/{s}-{t}.npz'); return z['B'].astype('f8'),z['A'].astype('f8')
def sv(B,A):
    rb=np.linalg.qr(B,mode='r'); ra=np.linalg.qr(A.swapaxes(1,2),mode='r')
    return np.linalg.svd(rb@ra.swapaxes(1,2),compute_uv=False)
K=[0,1,2,4,8]
def tail(s,n): return [float((( s[:,k:]**2).sum(1)/n).mean()) for k in K]
pairs=[('yelp','yelp'),('amazon','amazon'),('rte','rte'),('mnli','mnli'),('yelp','amazon'),('imdb','yelp'),('mnli','rte'),('mnli','cb'),('yelp','sst2'),('mnli','yahoo')]
print('nguon dich seed_s seed_t nhanh', *[f'k={k}' for k in K],'so_module_phan_du_thang_o_k=2',sep='\t')
for s,t in pairs:
  for a,b in [(27,47),(47,27)]:
    Bs,As=load(s,a);Bt,At=load(t,b)
    st=sv(Bt,At);n=(st**2).sum(1)
    base=tail(st,n);print(s,t,a,b,'doc_lap',*[f'{v:.3f}' for v in base],'',sep='\t')
    ip=np.einsum('mij,mij->m',Bs.swapaxes(1,2)@Bt,(As@At.swapaxes(1,2)))
    ns=(sv(Bs,As)**2).sum(1)
    for name,al in [('a=1',np.ones(len(n))),('a_toi_uu',ip/ns)]:
        S=sv(np.concatenate([Bt,-al[:,None,None]*Bs],2),np.concatenate([At,As],1))
        win=int(((S[:,2:]**2).sum(1)<(st[:,2:]**2).sum(1)).sum())
        print(s,t,a,b,name,*[f'{v:.3f}' for v in tail(S,n)],win,sep='\t')
