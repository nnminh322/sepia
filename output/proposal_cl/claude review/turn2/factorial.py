"""Bang 2x2 (mean | attention pooling) x (lap mau goc | cap doi chung), hoc tren vai task dau roi dong bang, cham tren task chua dung de hoc.
Hai nhanh du lieu dung CUNG than cau, CUNG so cau, CUNG so buoc; chi khac dong chi dan di kem. Bien: GOC, DOI, CHEO, CUOI = dau ra encode_tokens.py; K = so task dau; GHI = tep csv."""
import csv, itertools, json, os, numpy as np, torch
from sklearn.covariance import oas
torch.set_num_threads(int(os.environ.get('LUONG', 2))); KET = []
def doc(d): return json.load(open(d + '/rows.json')), np.load(d + '/off.npy'), torch.from_numpy(np.load(d + '/tok24.npy').astype(np.float32))
R, TOK, LEN = [], [], []
for ten in ('GOC', 'DOI', 'CHEO', 'CUOI'): a, o, t = doc(os.environ[ten]); R += [dict(r, bo=ten) for r in a]; TOK.append(t); LEN += list(np.diff(o))
TOK = torch.cat(TOK); off = np.r_[0, np.cumsum(LEN)]; g = lambda f: np.array([f(r) for r in R])
T = sorted({r['ti'] for r in R}); ix = {t: i for i, t in enumerate(T)}; bo, kind, ti, tc = g(lambda r: r['bo']), g(lambda r: r['kind']), g(lambda r: ix[r['ti']]), g(lambda r: ix[r['tc']])
ns, ni = g(lambda r: r.get('ns', 0)), g(lambda r: r['ni'])
REQ = {t: t for t in T}; REQ.update(imdb='2', sst2='2', amazon='5', yelp='5', mnli='nli3', cb='nli3'); req = np.array([REQ[t] for t in T]); dif = req[ti] != req[tc]
tr = (bo == 'GOC') & (kind == 'train'); seg = torch.from_numpy(np.repeat(np.arange(len(R)), LEN)); pos = np.arange(off[-1]) - np.repeat(off[:-1], LEN)
def gop(w):   # trung binh co trong so tung token -> vector cau
    s = torch.zeros(len(R)).index_add(0, seg, w); z = torch.zeros(len(R), 1024)
    for a in range(0, len(TOK), 60000): z.index_add_(0, seg[a:a+60000], TOK[a:a+60000] * w[a:a+60000, None])
    return z / s.clamp(min=1e-9)[:, None]
MEAN = gop(torch.ones(len(TOK)))
def lay(I): j = np.concatenate([np.arange(off[i], off[i+1]) for i in I]); return torch.from_numpy(j), torch.from_numpy(np.repeat(np.arange(len(I)), [off[i+1] - off[i] for i in I]))
def att(s, sg, n): m = torch.full((n,), -torch.inf).scatter_reduce(0, sg, s, 'amax'); e = (s - m.detach()[sg]).exp(); return e / torch.zeros(n).index_add(0, sg, e)[sg]
def maha(Z):
    X = Z[tr].astype(np.float64); y = ti[tr]; m = np.array([X[y == k].mean(0) for k in range(len(T))]); C = oas(X - m[y], assume_centered=True)[0]; W = np.linalg.solve(C + 1e-9 * np.trace(C) / len(C) * np.eye(len(C)), m.T); return (Z @ W - .5 * (m * W.T).sum(1)).argmax(1)
def mahaW(Z, J):   # metric hoc tu cap doi chung: cong them phuong sai trong cung chi dan cua du lieu dung de hoc
    X = Z[tr].astype(np.float64); y = ti[tr]; m = np.array([X[y == k].mean(0) for k in range(len(T))]); D = X - m[y]; X2 = Z[J].astype(np.float64); y2 = ti[J]; D2 = X2 - np.array([X2[y2 == k].mean(0) for k in y2]); C = np.r_[D / len(D) ** .5, D2 / len(D2) ** .5] * len(D) ** .5
    C = oas(C, assume_centered=True)[0]; W = np.linalg.solve(C + 1e-9 * np.trace(C) / len(C) * np.eye(len(C)), m.T); return (Z @ W - .5 * (m * W.T).sum(1)).argmax(1)
def cos(Z): u = Z / np.linalg.norm(Z, axis=1, keepdims=True); c = np.array([u[tr & (ti == k)].mean(0) for k in range(len(T))]); c /= np.linalg.norm(c, axis=1, keepdims=True); return (u @ c.T).argmax(1)
def cham(Z, J=None):
    o = {}
    for nm, f in (('cos', cos), ('maha', maha)) + ((('mahaW', lambda Z: mahaW(Z, J)),) if J is not None else ()):
        p = f(Z); yc = lambda M: round(100 * np.mean(req[p[M]] == req[ti[M]]), 1)
        for b, h in (('GOC', ''), ('CUOI', '_cuoi')): o[nm + '_goc' + h] = yc((bo == b) & (kind == 'goc')); o[nm + '_vl' + h] = yc((bo == b) & (kind == 'vietlai')); o[nm + '_mt' + h] = yc((bo == b) & (kind == 'xungdot') & dif); o[nm + '_mtvl' + h] = yc((bo == b) & (kind == 'vietlai+xungdot') & dif)
    return o
def train(B, seed, is_att, cheo, buoc=240):
    lab = np.full(len(T), -1); lab[B] = np.arange(len(B)); J = np.r_[np.where(tr & np.isin(ti, B))[0], np.where((bo == ('CHEO' if cheo else 'DOI')) & np.isin(ti, B) & np.isin(tc, B))[0]]
    if not cheo:   # DOI: cung than cau voi cac cap CHEO trong B. Hang thu q cua DOI ung voi hang q cua CHEO
        c = np.where(bo == 'CHEO')[0]; d = np.where(bo == 'DOI')[0]; J = np.r_[np.where(tr & np.isin(ti, B))[0], d[np.isin(ti[c], B) & np.isin(tc[c], B)]]
    torch.manual_seed(seed); r = np.random.default_rng(seed); X = MEAN[J]; mu, sd = X.mean(0), TOK[lay(J)[0][::7]].std(0) + 1e-6
    w = torch.nn.Parameter(torch.empty(1024).uniform_(-1 / 32, 1 / 32)); P = torch.nn.Parameter(torch.eye(1024)); H = torch.nn.Linear(1024, len(B)); o = torch.optim.AdamW([{'params': [w]}, {'params': [P], 'lr': float(os.environ.get('LRP', 1e-4))}, {'params': H.parameters()}], 1e-3, weight_decay=1e-2)
    y = torch.from_numpy(lab[ti]); q = []
    for _ in range(buoc):
        if len(q) < 32: q = list(r.permutation(J))
        b = np.array(q[:32]); q = q[32:]
        if is_att: j, sg = lay(b); t = (TOK[j] - mu) / sd; a = att(t @ w, sg, len(b)); z = torch.zeros(len(b), 1024).index_add(0, sg, t * a[:, None])
        else: z = (MEAN[b] - mu) / sd
        l = torch.nn.functional.cross_entropy(H(z @ P), y[b]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad():
        if is_att: v = w / sd; a = att(TOK @ v, seg, len(R)); z = gop(a)
        else: a = None; z = MEAN
        Z = ((z - mu) / sd) @ P; dung = (H(Z[J]).argmax(1) == y[J]).float().mean().item()
        if is_att: chi = torch.from_numpy((pos >= np.repeat(ns, LEN)) & (pos < np.repeat(ns + ni, LEN))); tl = torch.zeros(len(R)).index_add(0, seg, a * chi).numpy()
    return dict(cham(Z.numpy(), J), train=round(100 * dung, 1), chidan=round(float(tl[(bo == 'GOC') & (kind == 'xungdot')].mean()), 2) if is_att else '', chidan_cuoi=round(float(tl[(bo == 'CUOI') & (kind == 'xungdot')].mean()), 2) if is_att else '')
if os.environ.get('NEN'):
    chi = torch.from_numpy(((pos >= np.repeat(ns, LEN)) & (pos < np.repeat(ns + ni, LEN))) | np.repeat(ni == 0, LEN)).float(); L = np.repeat(LEN, LEN)
    for nm, w in (('mean toan input', torch.ones(len(TOK))), ('vung chi dan, biet ranh gioi luc test', chi), ('16 token dau', torch.from_numpy(pos < 16).float()), ('32 token dau', torch.from_numpy(pos < 32).float()), ('16 token dau + 16 token cuoi', torch.from_numpy((pos < 16) | (pos >= L - 16)).float())): print(nm, cham(gop(w).numpy()), flush=True)
elif os.environ.get('CUNG'):   # cung task luc hoc va luc cham: hai lop yeu cau trong ho cam xuc, tach theo than cau, cung so cau, cung bo phan loai tuyen tinh
    import hashlib; h = g(lambda r: int(hashlib.md5(r['body'].encode()).hexdigest()[:8], 16) % 3); S = [ix[t] for t in ('imdb', 'sst2', 'amazon', 'yelp')]; inS = np.isin(ti, S) & np.isin(tc, S) & (bo == 'GOC'); y = torch.from_numpy((req[ti] == '5').astype(int)); go = np.isin(kind, ('train', 'goc'))
    for seed, a, c in itertools.product(range(5), (0, 1), (0, 1)):
        o = {'goc': [], 'xungdot': [], 'vietlai+xungdot': []}
        for f in range(3):
            r = np.random.default_rng(seed); A = np.where(inS & go & (h != f))[0]; X = np.where(inS & (kind == 'xungdot') & dif & (h != f))[0]; n = min(len(A), 2 * len(X)); J = np.r_[r.choice(X, n // 2, replace=False), r.choice(A, n - n // 2, replace=False)] if c else r.choice(A, n, replace=False)
            torch.manual_seed(seed); mu, sd = MEAN[J].mean(0), TOK[lay(J)[0][::7]].std(0) + 1e-6; w = torch.nn.Parameter(torch.empty(1024).uniform_(-1 / 32, 1 / 32)); H = torch.nn.Linear(1024, 2); op = torch.optim.AdamW([w, *H.parameters()], 1e-3, weight_decay=1e-2)
            def z_(I):
                if not a: return (MEAN[I] - mu) / sd
                j, sg = lay(I); t = (TOK[j] - mu) / sd; return torch.zeros(len(I), 1024).index_add(0, sg, t * att(t @ w, sg, len(I))[:, None])
            q = []
            for _ in range(240):
                if len(q) < 32: q = list(r.permutation(J))
                b = np.array(q[:32]); q = q[32:]; l = torch.nn.functional.cross_entropy(H(z_(b)), y[b]); op.zero_grad(); l.backward(); op.step()
            with torch.no_grad():
                for nm in o:
                    K = np.where(inS & (kind == nm) & (h == f) & (dif if nm != 'goc' else True))[0]; o[nm] += [v for i in range(0, len(K), 64) for v in (H(z_(K[i:i+64])).argmax(1) == y[K[i:i+64]]).tolist()]
        print('seed %d attention %d doi chung %d | goc %.1f | mau thuan %.1f | mau thuan + viet lai %.1f | n train %d' % (seed, a, c, *[100 * np.mean(v) for v in o.values()], len(J)), flush=True)
else:
    base = [ix[t] for t in ('agnews', 'boolq', 'dbpedia', 'multirc', 'qqp', 'wic', 'yahoo')]
    for k in map(int, os.environ['K'].split(',')):
        S = [np.array(base)] if k == 7 else [np.sort(np.random.default_rng(100 + s).permutation(base)[:k]) for s in range(int(os.environ.get('TAP', 4)))]
        for (si, B), seed, a, c in itertools.product(enumerate(S), eval(os.environ.get('HAT', 'range(3)')), eval(os.environ.get('GOP', '(0, 1)')), (0, 1)):
            d = dict(k=k, tap=si, task=' '.join(T[b] for b in B), seed=seed, attention=a, doichung=c, **train(B, seed, a, c)); KET.append(d)
            with open(os.environ['GHI'], 'w', newline='') as f: v = csv.DictWriter(f, list(KET[0])); v.writeheader(); v.writerows(KET)
    print(len(KET), 'lan chay')
