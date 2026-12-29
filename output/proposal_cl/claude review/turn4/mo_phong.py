"""Mo phong tuyen tinh: dich y = M_t x + nhieu, adapter hang r. So cac cach dung expert cu M_s khi hoc task moi.
Quan he: 'phan du' M_t = M_s + D (D hang 2); 'doi dau ra' M_t = O M_s (cung dac trung vao, anh xa ra khac); 'khong lien quan'.
Do sai so = ||M - M_t||_F^2 / ||M_t||_F^2 (x ~ N(0, I)), quen = sai so tren nguon neu ghi de. Trung vi tren S lan lap."""
import torch, sys
torch.set_num_threads(int(__import__("os").environ.get("LUONG", 2))); torch.set_default_dtype(torch.float32); d, r, S = 32, 4, 24; sig = .3
def lr(k, g, c=1.): return c * torch.randn(S, d, k, generator=g) @ torch.randn(S, k, d, generator=g) / (d * k) ** .5
def nhan(M, n, g): X = torch.randn(S, d, n, generator=g); return X, M @ X + sig * torch.randn(S, d, n, generator=g)
def svd(M, k): U, s, V = torch.linalg.svd(M); q = s[:, :k].sqrt(); return U[:, :, :k] * q[:, None], V[:, :k] * q[..., None]
def hoc(X, Y, B, A, nen=None, hoc_a=True, hoc_b=True, alpha=False, T=4000, moc=(20, 100, 4000)):
    n = X.shape[2]; B, A = B.clone().requires_grad_(hoc_b), A.clone().requires_grad_(hoc_a); al = torch.ones(S, 1, 1, requires_grad=True) if alpha else torch.ones(S, 1, 1); nen = torch.zeros(S, d, d) if nen is None else nen
    P = [p for p in (B, A, al) if p.requires_grad]; op = torch.optim.Adam(P, lr=.01); ra = {}
    for t in range(1, T + 1):
        M = al * nen + B @ A; l = ((M @ X - Y) ** 2).sum((1, 2)).div(n).sum(); op.zero_grad(); l.backward(); op.step()
        if t in moc: ra[t] = (al * nen + B @ A).detach()
    return ra
e = lambda M, Mt: ((M - Mt) ** 2).sum((1, 2)).div((Mt ** 2).sum((1, 2))).median().item()
for qh in ('phan du', 'doi dau ra', 'khong lien quan')[:int(__import__('os').environ.get('SO_QH', 3))]:
    for n in [int(v) for v in sys.argv[1:]]:
        g = torch.Generator().manual_seed(1); Ms = lr(4, g); Mt = Ms + lr(2, g, .5) if qh == 'phan du' else torch.linalg.qr(torch.randn(S, d, d, generator=g))[0] @ Ms if qh == 'doi dau ra' else lr(4, g)
        Xs, Ys = nhan(Ms, 512, g); Bs, As = svd(Ys @ Xs.mT @ torch.linalg.inv(Xs @ Xs.mT), 4); Mh = Bs @ As; X, Y = nhan(Mt, n, g)
        A0 = torch.randn(S, r, d, generator=g) / d ** .5; B0 = torch.zeros(S, d, r); C = {}
        C['doc lap'] = hoc(X, Y, B0, A0); C['doc lap, hang 8'] = hoc(X, Y, torch.zeros(S, d, 8), torch.randn(S, 8, d, generator=g) / d ** .5); C['khoi tao tu cu'] = hoc(X, Y, Bs, As); C['xep chong, he so 1'] = hoc(X, Y, B0, A0, Mh); C['xep chong, he so hoc'] = hoc(X, Y, B0, A0, Mh, alpha=True); C['giu A cu, hoc B'] = hoc(X, Y, B0, As, hoc_a=False)
        print(f'{qh} | n={n} | dung thang expert cu {e(Mh, Mt):.2f}'); [print(f'   {k:22s}', '  '.join(f'buoc {t}: {e(M, Mt):.3f}' for t, M in v.items()), f"| quen neu ghi de {e(v[4000], Ms):.2f}" if k == 'khoi tao tu cu' else '') for k, v in C.items()]; sys.stdout.flush()
