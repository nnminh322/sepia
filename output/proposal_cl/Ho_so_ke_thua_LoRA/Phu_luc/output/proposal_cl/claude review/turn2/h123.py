"""H1, H2, H3 va dieu kien con thieu (du lieu train co ghep cheo hay khong). Bien: OUT (dau ra cua encode_tokens.py), PHAN = tang | pool."""
import hashlib, json, os, warnings, numpy as np, torch; warnings.filterwarnings('ignore')
from sklearn.covariance import oas
from sklearn.linear_model import LogisticRegression
O = os.environ['OUT']; R = json.load(open(O + '/rows.json')); G = np.load(O + '/reg.npy'); off = np.load(O + '/off.npy')
T = sorted({r['ti'] for r in R}); ix = {t: i for i, t in enumerate(T)}; g = lambda f: np.array([f(r) for r in R])
kind, ti, tc = g(lambda r: r['kind']), g(lambda r: ix[r['ti']]), g(lambda r: ix[r['tc']]); al = g(lambda r: r['ni'] / r['n']); ni = g(lambda r: r['ni'])
REQ = {t: t for t in T}; REQ.update(imdb='2', sst2='2', amazon='5', yelp='5', mnli='nli3', cb='nli3'); req = np.array([REQ[t] for t in T]); dif = req[ti] != req[tc]
tr, go = kind == 'train', kind == 'goc'; X1, X2, PV = (kind == 'xungdot') & dif, (kind == 'vietlai+xungdot') & dif, kind == 'vietlai'
h = g(lambda r: int(hashlib.md5(r['body'].encode()).hexdigest()[:8], 16) % 5); S = [ix[t] for t in ('imdb', 'sst2', 'amazon', 'yelp')]; inS = np.isin(ti, S) & np.isin(tc, S); y2 = (req[ti] == '5').astype(int)
z = lambda l: al[:, None] * G[:, l, 0].astype(float) + (1 - al)[:, None] * G[:, l, 1]
def maha(X, y, V):
    k = np.unique(y); m = np.array([X[y == a].mean(0) for a in k]); C = oas(X - m[np.searchsorted(k, y)], assume_centered=True)[0]; W = np.linalg.solve(C + 1e-9 * np.trace(C) / len(C) * np.eye(len(C)), m.T); return k[(V @ W - .5 * (m * W.T).sum(1)).argmax(1)]
f = lambda p, m, w: 100 * np.mean(req[p[m]] == req[w[m]])
def split(fold, cheo, seed=1):   # hai lop yeu cau trong ho cam xuc, cung so cau train
    A = np.where(inS & (h != fold) & (tr | go))[0]; B = np.where(inS & (h != fold) & X1)[0]; r = np.random.default_rng(seed); n = min(2 * len(B), len(A)); b = B[:0] if not cheo else r.choice(B, n // 2, replace=False)
    return np.r_[b, r.choice(A, n - len(b), replace=False)].astype(int)
if os.environ['PHAN'] == 'tang':
    print('H2: tung tang, z gop. Mahalanobis 15 task fit tren cau goc: dung ID cau goc | viet lai: dung yeu cau | mau thuan: theo yeu cau | mau thuan + viet lai || logistic hai lop tren cau mau thuan (va viet lai): train cau goc | train ghep cheo')
    for l in (0, 2, 4, 6, 9, 12, 15, 18, 21, 24):
        X = z(l); p = maha(X[tr], ti[tr], X); o = {}
        for ch in (0, 1):
            for q, M in (('a', X1), ('b', X2)): o[ch, q] = []
            for k in range(5):
                J = split(k, ch); s = X[J].std(0) + 1e-6; c = LogisticRegression(max_iter=500, C=.1).fit(X[J] / s, y2[J])
                for q, M in (('a', X1), ('b', X2)): K = np.where(inS & M & (h == k))[0]; o[ch, q] += list(c.predict(X[K] / s) == y2[K])
        print('tang %2d  %5.1f | %5.1f | %5.1f | %5.1f || %5.1f %5.1f | %5.1f %5.1f' % (l, 100 * np.mean(p[go] == ti[go]), f(p, PV, ti), f(p, X1, ti), f(p, X2, ti), *[100 * np.mean(o[a]) for a in ((0, 'a'), (0, 'b'), (1, 'a'), (1, 'b'))]), flush=True)
else:
    tok = np.load(O + '/tok24.npy', mmap_mode='r'); torch.set_num_threads(2)
    def chuan(I):   # chuan hoa chi bang token cua cau train duoc phep thay
        global mu, sd; a = np.concatenate([np.asarray(tok[off[i]:off[i+1]:5], np.float32) for i in I]); mu, sd = torch.tensor(a.mean(0)), torch.tensor(a.std(0) + 1e-6)
    chuan(np.where(tr)[0])
    if os.environ.get('CHEO'):   # noi them cac cap doi chung (encode_tokens.py voi CHEO=1), chi dung de hoc w
        Rc = json.load(open(os.environ['CHEO'] + '/rows.json')); oc = np.load(os.environ['CHEO'] + '/off.npy'); tc_ = np.load(os.environ['CHEO'] + '/tok24.npy', mmap_mode='r'); nR = len(R); off = np.r_[off, off[-1] + oc[1:]]; tok = np.concatenate([tok, tc_])
        yc = np.array([ix[r['ti']] for r in Rc]); cc = np.array([ix[r['tc']] for r in Rc]); ni = np.r_[ni, [r['ni'] for r in Rc]]
    def batch(I):
        L = max(off[i+1] - off[i] for i in I); H = torch.zeros(len(I), L, 1024); M = torch.zeros(len(I), L, dtype=torch.bool)
        for j, i in enumerate(I): n = off[i+1] - off[i]; H[j, :n] = torch.from_numpy(np.asarray(tok[off[i]:off[i+1]], np.float32)); M[j, :n] = True
        return (H - mu) / sd, M
    class Pool(torch.nn.Module):   # dung muc 5.2: alpha = softmax(w^T h), them dau phan loai tuyen tinh
        def __init__(s, k, att): super().__init__(); s.w = torch.nn.Linear(1024, 1, bias=False); torch.nn.init.zeros_(s.w.weight); s.c = torch.nn.Linear(1024, k); s.att = att
        def rep(s, H, M): a = (s.w(H).squeeze(-1) if s.att else H.new_zeros(H.shape[:2])).masked_fill(~M, -torch.inf).softmax(1); return (H * a[..., None]).sum(1), a
        def forward(s, H, M): return s.c(s.rep(H, M)[0])
    def fit(J, y, k, att, seed, ep):
        torch.manual_seed(seed); m = Pool(k, att); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); r = np.random.default_rng(seed)
        for e in range(ep):
            q = r.permutation(J); q = np.concatenate([b[np.argsort(off[b+1] - off[b])] for b in np.array_split(q, max(1, len(q) // 256))])
            bs = [q[i:i+32] for i in range(0, len(q), 32)]; r.shuffle(bs) if False else None
            for b in bs: H, M = batch(b); l = torch.nn.functional.cross_entropy(m(H, M), torch.tensor(y[b])); o.zero_grad(); l.backward(); o.step()
        return m
    @torch.no_grad()
    def run(m, I):
        I = I[np.argsort(off[I+1] - off[I])]; P, Z, A = [], [], []
        for b in [I[i:i+32] for i in range(0, len(I), 32)]:
            H, M = batch(b); r, a = m.rep(H, M); Z.append(r.numpy()); P.append(m.c(r).argmax(1).numpy()); A += [a[j, :ni[i]].sum().item() for j, i in enumerate(b)]
        return I, np.concatenate(P), np.concatenate(Z), np.array(A)
    seed = int(os.environ.get('SEED', 0)); full = np.zeros((len(R), 1024)); I0 = np.where(tr)[0]; te = np.where(~tr)[0]
    if os.environ['VIEC'] == '15':
        for att in (False, True):
            m = fit(I0, ti, len(T), att, seed, 12); p = np.zeros(len(R), int); w = np.zeros(len(R))
            for I in (I0, te): i, q, r, a = run(m, I); p[i] = q; full[i] = r; w[i] = a
            u = full / np.linalg.norm(full, axis=1, keepdims=True); c = np.array([full[tr & (ti == k)].mean(0) for k in range(len(T))]); c /= np.linalg.norm(c, axis=1, keepdims=True); pc = (u @ c.T).argmax(1); pm = maha(full[tr], ti[tr], full)
            for nm, q in (('dau phan loai', p), ('prototype + cosine (muc 5.3)', pc), ('Mahalanobis', pm)):
                print('seed %d %-17s %-28s goc %5.1f | viet lai %5.1f | mau thuan: theo yeu cau %5.1f theo noi dung %5.1f | mau thuan + viet lai %5.1f' % (seed, 'attention pooling' if att else 'mean pooling', nm, 100 * np.mean(q[go] == ti[go]), f(q, PV, ti), f(q, X1, ti), f(q, X1, tc), f(q, X2, ti)), flush=True)
            print('   trong so dat vao vung chi dan: cau goc %.2f, cau mau thuan %.2f (ty le token %.2f)' % (w[go].mean(), w[X1].mean(), al[X1].mean()), flush=True)
    elif os.environ['VIEC'] == 'co_dinh':   # hop le voi CL: hoc w tren vai task dau (khong thuoc hai ho kiem tra), dong bang, roi chi them prototype
        base = [ix[t] for t in ('agnews', 'boolq', 'dbpedia', 'multirc', 'qqp', 'wic', 'yahoo')]
        for k in (2, 3, 5, 7):
            for sd0 in ((seed,) if k == 7 else (seed, seed + 1, seed + 2)):
                B = np.random.default_rng(sd0).permutation(base)[:k]; I0 = np.where(tr & np.isin(ti, B))[0]; chuan(I0); lab = np.full(len(T), -1); lab[B] = np.arange(k)
                J, yy = I0, lab[ti]
                if os.environ.get('CHEO'): J = np.r_[I0, nR + np.where(np.isin(yc, B) & np.isin(cc, B))[0]]; yy = lab[np.r_[ti, yc]]
                m = fit(J, yy, k, True, sd0, max(12, 84 // k)); i, _, r, a = run(m, np.arange(len(R))); full[i] = r; w = np.zeros(len(R)); w[i] = a
                u = full / np.linalg.norm(full, axis=1, keepdims=True); c = np.array([full[tr & (ti == q)].mean(0) for q in range(len(T))]); c /= np.linalg.norm(c, axis=1, keepdims=True)
                for nm, q in (('prototype + cosine', (u @ c.T).argmax(1)), ('Mahalanobis', maha(full[tr], ti[tr], full))):
                    print('w hoc tren %d task (%s), dong bang | %-18s goc %5.1f | viet lai %5.1f | mau thuan %5.1f | mau thuan + viet lai %5.1f | trong so vao chi dan %.2f' % (k, ','.join(T[b] for b in B), nm, 100 * np.mean(q[go] == ti[go]), f(q, PV, ti), f(q, X1, ti), f(q, X2, ti), w[X1].mean()), flush=True)
    else:
        for att in (False, True):
            for ch in (0, 1):
                o = {'goc': [], 'mt': [], 'mt+vl': []}; ww = []
                for k in range(5):
                    m = fit(split(k, ch), y2, 2, att, seed, 12)
                    for q, M in (('goc', go), ('mt', X1), ('mt+vl', X2)):
                        K = np.where(inS & M & (h == k))[0]
                        if len(K): i, p, _, a = run(m, K); o[q] += list(p == y2[i]); ww += list(a) if q == 'mt' else []
                print('seed %d hai lop yeu cau, %-17s train %-9s goc %5.1f | mau thuan %5.1f | mau thuan + viet lai %5.1f | trong so vao chi dan %.2f' % (seed, 'attention pooling' if att else 'mean pooling', 'ghep cheo' if ch else 'cau goc', *[100 * np.mean(v) for v in o.values()], np.mean(ww)), flush=True)
