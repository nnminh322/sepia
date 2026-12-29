"""Router fit chi tren 128 mau goc moi task, cham tren bon dieu kien. Bien: OUT, REPO (goc sepia, de goi SigRoute)."""
import json, os, re, sys, collections, numpy as np
from sklearn.covariance import oas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
OUT = os.environ['OUT']; R = json.load(open(OUT + '/rows.json')); E = np.load(OUT + '/emb.npy').astype(np.float64); D = json.load(open(OUT + '/defs.json'))
T = sorted(D); ix = {t: i for i, t in enumerate(T)}
kind = np.array([r['kind'] for r in R]); ti = np.array([ix.get(r['ti'], -1) for r in R]); tc = np.array([ix.get(r['tc'], -1) for r in R])
ni = np.array([r['ni'] for r in R]); n = np.array([r['n'] for r in R]); al = ni / n
REQ = {t: t for t in T}; REQ.update(imdb='tot_xau', sst2='tot_xau', amazon='5muc', yelp='5muc', mnli='nli3', cb='nli3')   # cung bo nhan va cung cau hoi
req = np.array([REQ[t] for t in T]); tr = kind == 'train'; Q = np.where(~tr & (kind != 'chi_chidan'))[0]
pool = lambda l, a: a[:, None] * E[:, l, 0] + (1 - a)[:, None] * E[:, l, 1]
Z, Z0 = pool(1, al), pool(0, al)
class Maha:
    def __init__(s, X, y):
        s.k = np.unique(y); s.m = np.array([X[y == k].mean(0) for k in s.k]); S = oas(X - s.m[np.searchsorted(s.k, y)], assume_centered=True)[0]
        s.W = np.linalg.solve(S + 1e-9 * np.trace(S) / len(S) * np.eye(len(S)), s.m.T); s.b = -.5 * (s.m * s.W.T).sum(1)
    def score(s, X): return X @ s.W + s.b
    def predict(s, X): return s.k[s.score(X).argmax(1)]
def l2(X, y, V): m = np.array([X[y == k].mean(0) for k in range(15)]); return ((V[:, None] - m[None]) ** 2).sum(-1).argmin(1)
def sub(X, y, V, r=32):
    o = []
    for k in range(15):
        A = X[y == k]; m = A.mean(0); U = np.linalg.svd(A - m, full_matrices=False)[2][:r]; d = V - m; o.append((d ** 2).sum(1) - ((d @ U.T) ** 2).sum(1))
    return np.array(o).argmin(0)
def tfidf(a, b, y, ng=(1, 2)):
    v = TfidfVectorizer(ngram_range=ng, sublinear_tf=True); X = v.fit_transform(a); m = np.array([np.asarray(X[y == k].mean(0))[0] for k in range(15)]); m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    return (v.transform(b) @ m.T).argmax(1)
body = [r['body'] for r in R]; head = [r['head'] for r in R]
FIELD = re.compile(r'(?im)^(title|text|question|passage|paragraph|sentence 1|sentence 2|first sentence|second sentence|word|answer|candidate answer|a|b)\s*:')
bare = [FIELD.sub('', b) for b in body]
form = np.array([[len(b), b.count('\n')] + [int(f in {m.lower() for m in FIELD.findall(b)}) for f in ('title','text','question','passage','paragraph','sentence 1','first sentence','word','a')] for b in body], float)
pick = lambda L, I: [L[i] for i in I]; I = np.where(tr)[0]; y = ti[tr]; P = {}
rf = lambda F: RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=4).fit(F[tr], y).predict(F[Q])
P['do dai (so token noi dung)'] = rf((n - ni)[:, None].astype(float))
P['hinh thuc (do dai + ten truong)'] = rf(form)
look = {D[t]: ix[t] for t in T}; P['tra bang dong instruction'] = np.array([look.get(head[i], ix['copa']) for i in Q])
P['TF-IDF chi noi dung, bo ten truong'] = tfidf(pick(bare, I), pick(bare, Q), y)
P['TF-IDF toan cau'] = tfidf([head[i] + '\n' + body[i] for i in I], [head[i] + '\n' + body[i] for i in Q], y)
P['tang 0, chi noi dung, Mahalanobis'] = Maha(E[tr, 0, 1], y).predict(E[Q, 0, 1])
P['tang 0 toan cau, Mahalanobis'] = Maha(Z0[tr], y).predict(Z0[Q])
P['tang 24 toan cau, L2'] = l2(Z[tr], y, Z[Q])
M = Maha(Z[tr], y); P['tang 24 toan cau, Mahalanobis'] = M.predict(Z[Q])
P['tang 24 toan cau, khong gian con r32'] = sub(Z[tr], y, Z[Q])
sd = Z[tr].std(0); P['tang 24 toan cau, logistic'] = LogisticRegression(max_iter=500, C=.1).fit(Z[tr] / sd, y).predict(Z[Q] / sd)
P['tang 24 toan cau, MLP'] = MLPClassifier((64,), max_iter=300, random_state=0).fit(Z[tr] / sd, y).predict(Z[Q] / sd)
if os.environ.get('REPO'):
    sys.path.insert(0, os.environ['REPO']); from src.sigroute.router.router import TBDPENRouter
    s = TBDPENRouter(d=1024, K=5, til_degradation=False, router_mode='copula', copula_rank=8, partition_seed=7, device='cpu')
    for k, t in enumerate(T): s.add_task(t, Z[tr][y == k])
    r0, r8 = s._copula_scores(Z[Q]); P['tang 24 toan cau, SigRoute K5 r8'] = r8.argmax(1)
has = [t for t in T if D[t]]; only = {R[i]['head']: E[i, 1, 0] for i in np.where(kind == 'chi_chidan')[0]}; A = np.array([only[D[t]] for t in has])
near = lambda V: np.array([ix[has[((A - v) ** 2).sum(1).argmin()]] for v in V])
zero = ni[Q] == 0; p = near(np.array([only.get(head[i], A[0]) for i in Q])); p[zero] = ix['copa']; P['ma hoa rieng instruction, gan nhat'] = p
span = np.array([t != 'copa' for t in np.array(T)[y]]); ms = Maha(E[tr, 1, 0][span], y[span]); p = ms.predict(E[Q, 1, 0]); p[zero] = ix['copa']; P['tang 24, chi vung instruction, Mahalanobis'] = p
P['tang 24, chi vung noi dung, Mahalanobis'] = Maha(E[tr, 1, 1], y).predict(E[Q, 1, 1])
k, a, c = kind[Q], ti[Q], tc[Q]; dif = req[a] != req[c]
print('%-46s' % 'router', 'goc | vietlai | xung dot doi yeu cau: theo chi dan / theo noi dung | xung dot + viet lai: theo chi dan / noi dung')
S = {}
for q, p in P.items():
    f = lambda mm, w: 100 * np.mean(req[p[mm]] == req[w[mm]])
    x, v = (k == 'xungdot') & dif, (k == 'vietlai+xungdot') & dif
    S[q] = [100 * np.mean(p[k == 'goc'] == a[k == 'goc']), 100 * np.mean(p[k == 'vietlai'] == a[k == 'vietlai']), f(k == 'vietlai', a), f(x, a), f(x, c), f(v, a), f(v, c)]
    print('%-46s' % q, ' '.join('%6.1f' % z for z in S[q]))
print('N', {q: int((k == q).sum()) for q in set(k)}, 'xungdot doi yc', int(((k == 'xungdot') & dif).sum()), 'viet lai', int(((k == 'vietlai+xungdot') & dif).sum()))
json.dump(S, open(OUT + '/scores.json', 'w'), indent=1); np.savez(OUT + '/pred.npz', Q=Q, **{str(j): p for j, p in enumerate(P.values())})
# --- luat alpha: giu nguyen hidden state, chi doi ty trong token chi dan khi pooling
x = Q[(k == 'xungdot') & dif]; print('\nalpha thuc te trong cau xung dot: trung vi %.2f, khoang tu phan vi %.2f-%.2f' % (np.median(al[x]), *np.quantile(al[x], [.25, .75])))
for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, 1)):
    j = x[(al[x] >= lo) & (al[x] < hi)]
    if len(j): print('alpha tu nhien %.2f-%.2f n=%d theo chi dan %.1f theo noi dung %.1f' % (lo, hi, len(j), *[100 * np.mean(req[M.predict(Z[j])] == req[w[j]]) for w in (ti, tc)]))
for g in (.02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9):
    p = M.predict(pool(1, np.full(len(R), g))[x]); print('alpha can thiep %.2f theo chi dan %.1f theo noi dung %.1f' % (g, 100 * np.mean(req[p] == req[ti[x]]), 100 * np.mean(req[p] == req[tc[x]])))
# --- du bao diem gay chi tu du lieu goc: bien do trung binh cua tung vung tren cau goc
G = Q[k == 'goc']; sc = lambda V: V @ M.W
sI, sC = sc(E[:, 1, 0]), sc(E[:, 1, 1]); hit = []
for i in x:
    u, w = ti[i], tc[i]; gi, gc = G[ti[G] == u], G[ti[G] == w]
    mi = (sI[gi, u] - sI[gi, w]).mean() + M.b[u] - M.b[w]; mc = (sC[gc, w] - sC[gc, u]).mean() + M.b[w] - M.b[u]
    hit.append((al[i] * mi > (1 - al[i]) * mc, M.score(Z[i:i+1])[0, u] > M.score(Z[i:i+1])[0, w]))
hit = np.array(hit); print('\ndu bao huong thang tu du lieu goc: khop %.1f%% (doan theo da so: %.1f%%)' % (100 * np.mean(hit[:, 0] == hit[:, 1]), 100 * max(hit[:, 1].mean(), 1 - hit[:, 1].mean())))
# --- thong tin co con trong z khong: hoc lai tren cau xung dot, tach theo noi dung (5 fold)
j = np.where(((kind == 'xungdot') | (kind == 'goc')) & np.isin(ti, [ix[t] for t in ('imdb','sst2','amazon','yelp')]))[0]
fold = np.array([hash_ % 5 for hash_ in [int.from_bytes(__import__('hashlib').md5(R[i]['body'].encode()).digest()[:4], 'big') for i in j]]); yq = req[ti[j]]
v = np.where((kind == 'vietlai+xungdot') | ((kind == 'vietlai') & np.isin(ti, [ix[t] for t in ('imdb','sst2','amazon','yelp')])))[0]
fv = np.array([int.from_bytes(__import__('hashlib').md5(R[i]['body'].encode()).digest()[:4], 'big') % 5 for i in v])
for name, X in (('toan cau z', Z), ('vung instruction', E[:, 1, 0]), ('vung noi dung', E[:, 1, 1]), ('tang 0 toan cau', Z0)):
    ok, ok2 = [], []
    for f in range(5):
        a0 = j[fold != f]; s = X[a0].std(0) + 1e-6; cl = LogisticRegression(max_iter=2000, C=.1).fit(X[a0] / s, req[ti[a0]])
        b0 = j[fold == f]; c0 = v[fv == f]; ok += list(cl.predict(X[b0] / s) == req[ti[b0]]); ok2 += list(cl.predict(X[c0] / s) == req[ti[c0]])
    print('hoc lai voi du lieu da tach tuong quan, %-18s: cung cach viet %.1f | cach viet moi %.1f' % (name, 100 * np.mean(ok), 100 * np.mean(ok2)))
