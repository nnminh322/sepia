"""Attention pooling hoc tu nhom dau co giup nhung nhom chua hoc khong? Du lieu goc, khong cau ghep. Extractor: gop (mean|att) + phep chieu; dong bang; Mahalanobis OAS tren moi lop. Bien: D, BO, NHOM (so nhom dau dung de hoc, 0 = tat ca), HAT, BUOC, TT (so thu tu lop)."""
import os, numpy as np, torch, torch.nn.functional as F, time
torch.set_num_threads(int(os.environ.get('LUONG', 2))); import tran as A
s = A.s; n = np.diff(s); G, K, T = A.G, A.K, A.T; H = torch.tensor(A.H.astype(np.float32)); P = torch.zeros(len(n), int(n.max()), 1024); Mk = torch.zeros(len(n), int(n.max()), dtype=torch.bool)
for i in range(len(n)): P[i, :n[i]] = H[s[i]:s[i+1]]; Mk[i, :n[i]] = 1
mu, sdv = H.mean(0), H.std(0); del H
def pool(w, x, m, att):
    if not att: return (x * m[..., None]).sum(1) / m.sum(1, keepdim=True)
    q = (((x - mu) / sdv) @ w / 32).masked_fill(~m, -1e9).softmax(1); return (q[..., None] * x).sum(1)
def hoc(ix, y, nc, att, seed, buoc):
    torch.manual_seed(seed); w = torch.randn(1024, requires_grad=True); W = torch.eye(1024).requires_grad_(); hd = torch.zeros(nc, 1024, requires_grad=True); b0 = torch.zeros(nc, requires_grad=True)
    op = torch.optim.Adam([dict(params=[w], lr=3e-2), dict(params=[W], lr=1e-4), dict(params=[hd, b0], lr=1e-2)])
    for k in range(buoc):
        j = ix[torch.randint(len(ix), (128,))]; L = int(n[j.numpy()].max()); z = F.normalize(pool(w, P[j, :L], Mk[j, :L], att) @ W, dim=1) * 16; l = F.cross_entropy(z @ hd.T + b0, y[j]); op.zero_grad(); l.backward(); op.step()
    with torch.no_grad(): Z = torch.cat([pool(w, P[i:i+512], Mk[i:i+512], att) for i in range(0, len(P), 512)]); return Z.double().numpy(), F.normalize(Z @ W, dim=1).double().numpy(), l.item()
def cham(Z, y, tr, N):
    a, u, b, v = Z[tr], y[tr], Z[~tr], y[~tr]; M = np.stack([a[u == k].mean(0) for k in range(K)]); p = A.maha(M, A.cov(a, u, M), b).argmax(1); c = (b @ (M / np.linalg.norm(M, axis=1, keepdims=True)).T).argmax(1)
    new = v // G >= N; r = lambda q: [round(100 * float((q // G == v // G).mean()), 2), round(100 * float((q == v).mean()), 2)] + ([round(100 * float((q == v)[new].mean()), 2)] if new.any() else []); return 'maha', r(p), 'cos', r(c)
if __name__ == '__main__':
    N = int(os.environ['NHOM']) or T; tr = A.tr; print(A.BO, 'hoc tu', N, 'nhom; [nhom dung, lop dung, lop dung tren nhom chua hoc]')
    for tt in range(int(os.environ.get('TT', 2))):
        C = A.C0 if tt == 0 else list(np.random.default_rng(tt).permutation(A.C0)); y = np.array([C.index(c) for c in A.yn]); ix = torch.tensor(np.flatnonzero(tr & (y < N * G))); yt = torch.tensor(y); print('thu tu', tt, 'mean khong hoc', *cham(A.X, y, tr, N), flush=True)
        for sd in range(int(os.environ.get('HAT', 2))):
            for att in (0, 1):
                t = time.time(); z, zw, ce = hoc(ix, yt, N * G, att, sd, int(os.environ.get('BUOC', 300))); print('thu tu', tt, 'seed', sd, 'attention' if att else 'mean+chieu', 'loss %.3f' % ce, *(('| gop', *cham(z, y, tr, N)) if att else ()), '| gop+chieu', *cham(zw, y, tr, N), round(time.time() - t), 'giay', flush=True)
