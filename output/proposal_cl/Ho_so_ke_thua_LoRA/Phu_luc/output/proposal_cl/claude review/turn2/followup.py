"""Kiem tra them sau analyze.py. (1) alpha khi fit lai router o cung ty trong. (2) cung z, cung bo phan loai, cung so mau: chi khac train co tach tuong quan hay khong.
(3) giu rieng ca nguon noi dung. (4) khoang tin cay bootstrap va tach theo ho. Bien: OUT."""
import json, os, warnings, hashlib, numpy as np; warnings.filterwarnings('ignore')
from sklearn.covariance import oas
from sklearn.linear_model import LogisticRegression
OUT = os.environ['OUT']; R = json.load(open(OUT + '/rows.json')); E = np.load(OUT + '/emb.npy').astype(np.float64); D = json.load(open(OUT + '/defs.json'))
T = sorted(D); ix = {t: i for i, t in enumerate(T)}; g = lambda f: np.array([f(r) for r in R])
kind, ti, tc = g(lambda r: r['kind']), g(lambda r: ix.get(r['ti'], -1)), g(lambda r: ix.get(r['tc'], -1)); al = g(lambda r: r['ni'] / r['n'])
REQ = {t: t for t in T}; REQ.update(imdb='2', sst2='2', amazon='5', yelp='5', mnli='nli3', cb='nli3'); req = np.array([REQ[t] for t in T]); tr = kind == 'train'
pool = lambda l, a: a[:, None] * E[:, l, 0] + (1 - a)[:, None] * E[:, l, 1]
class Maha:
    def __init__(s, X, y):
        s.k = np.unique(y); s.m = np.array([X[y == k].mean(0) for k in s.k]); S = oas(X - s.m[np.searchsorted(s.k, y)], assume_centered=True)[0]
        s.W = np.linalg.solve(S + 1e-9 * np.trace(S) / len(S) * np.eye(len(S)), s.m.T); s.b = -.5 * (s.m * s.W.T).sum(1)
    def predict(s, X): return s.k[(X @ s.W + s.b).argmax(1)]
dif = req[ti] != req[tc]; x = np.where((kind == 'xungdot') & dif)[0]; go = np.where(kind == 'goc')[0]
print('(1) fit lai o cung alpha: alpha | goc dung ID | xung dot theo chi dan / theo noi dung')
for a in (0, .02, .05, .1, .15, .2, .3, .5, .8, 1):
    X = pool(1, np.full(len(R), float(a))); p = Maha(X[tr], ti[tr]).predict(X)
    print('  %.2f %6.1f %6.1f %6.1f' % (a, 100 * np.mean(p[go] == ti[go]), 100 * np.mean(req[p[x]] == req[ti[x]]), 100 * np.mean(req[p[x]] == req[tc[x]])))
Z = pool(1, al); Z0 = pool(0, al); p = Maha(Z[tr], ti[tr]).predict(Z); rng = np.random.default_rng(0)
ci = lambda v: tuple(100 * np.quantile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], [.025, .975]))
v = req[p[x]] == req[ti[x]]; print('(4) Mahalanobis z, xung dot theo chi dan %.1f [%.1f, %.1f]' % (100 * v.mean(), *ci(v)))
for i, c in sorted({(ti[q], tc[q]) for q in x}):
    j = x[(ti[x] == i) & (tc[x] == c)]; print('   chi dan %-7s noi dung %-7s alpha %.2f  theo chi dan %5.1f  theo noi dung %5.1f' % (T[i], T[c], np.median(al[j]), 100 * np.mean(req[p[j]] == req[ti[j]]), 100 * np.mean(req[p[j]] == req[tc[j]])))
# (2)(3) hai lop yeu cau trong cam xuc: 2 muc hay 5 muc
S = [ix[t] for t in ('imdb', 'sst2', 'amazon', 'yelp')]; inS = np.isin(ti, S) & np.isin(tc, S); h = g(lambda r: int(hashlib.md5(r['body'].encode()).hexdigest()[:8], 16) % 5)
yb = req[np.clip(ti, 0, None)] == '5'
def go2(name, X, mode):
    res = {'goc': [], 'xungdot': [], 'vietlai+xungdot': []}
    groups = range(5) if mode == 'cau' else S
    for f in groups:
        held = (h == f) if mode == 'cau' else (tc == f)
        A = np.where(inS & ~held & np.isin(kind, ['goc', 'train']))[0]; B = np.where(inS & ~held & (kind == 'xungdot') & dif)[0]
        nB = len(B)
        for arm, I in (('tuong quan', A[:0]), ('tach', B)):
            r = np.random.default_rng(1); rest = r.choice(A, nB * 2 - len(I), replace=False) if nB * 2 - len(I) <= len(A) else A; J = np.r_[I, rest].astype(int); s = X[J].std(0) + 1e-6
            cl = LogisticRegression(max_iter=1000, C=.1).fit(X[J] / s, yb[J])
            for q in res:
                K = np.where(inS & held & (kind == q) & (dif if q != 'goc' else True))[0]
                if len(K): res[q].append((arm, cl.predict(X[K] / s) == yb[K]))
    out = []
    for arm in ('tuong quan', 'tach'):
        for q in res: out.append(100 * np.concatenate([b for a, b in res[q] if a == arm]).mean())
    print('  %-22s %-12s | train tuong quan: goc %.1f xung dot %.1f xung dot+viet lai %.1f | train tach: goc %.1f xung dot %.1f xung dot+viet lai %.1f' % (name, mode, *out))
print('(2)(3) cung so mau train, chi khac cach ghep; 2 lop, doan ngau nhien 50')
for nme, X in (('z tang 24', Z), ('tang 0 (khong ngu canh)', Z0), ('vung chi dan', E[:, 1, 0]), ('vung noi dung', E[:, 1, 1]), ('tang 0 vung noi dung', E[:, 0, 1])):
    for m in ('cau', 'nguon'): go2(nme, X, m)
