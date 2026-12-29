"""Dung bo truy van va trich hidden state T5-Large (encoder dong bang).
Bien moi truong: DATA (thu muc Long_Sequence), T5 (pytorch_model.bin), SPM (sentencepiece), OUT."""
import json, os, random, time, numpy as np, torch, sentencepiece as spm, torch.nn.functional as F
DATA, OUT = os.environ['DATA'], os.environ['OUT']
TASKS = ['agnews','amazon','boolq','cb','copa','dbpedia','imdb','mnli','multirc','qqp','rte','sst2','wic','yahoo','yelp']
FIVE = 'very negative, negative, neutral, positive, very positive'
PARA = {  # hai cach viet lai cua nhom, lay tu output/gap_audit/design.py
 'A': {'imdb':'Determine the sentiment polarity of the movie review below.','sst2':'Judge the sentiment conveyed by the following text.',
  'amazon':f'Classify the sentiment of this online shopping review using one of these categories: {FIVE}.','yelp':f'Determine the sentiment in the restaurant review below. Choose from {FIVE}.',
  'mnli':'Identify the logical relation between sentence 1 and sentence 2. Pick contradiction, entailment, or neutral.','cb':'What relationship holds between sentence 1 and sentence 2?'},
 'B': {'imdb':'Did the reviewer like the film? Assess the overall tone of the review.','sst2':'What opinion does the author express in this text, favorable or unfavorable?',
  'amazon':f'How does the customer feel about the product they bought online? Reply with a single rating ({FIVE}).','yelp':f'How does the diner feel about this restaurant? Assign a sentiment rating ({FIVE}).',
  'mnli':'Given the first sentence, does the second sentence follow, conflict with it, or remain undecided? Use entailment, contradiction, or neutral.','cb':'How are the two statements related in meaning?'}}
SENT, NLI = ['imdb','sst2','amazon','yelp'], ['mnli','cb','rte']
def rows():
    D, tr, te = {}, {}, {}
    for t in TASKS:
        a = json.load(open(f'{DATA}/{t}/train.json')); b = json.load(open(f'{DATA}/{t}/test.json'))
        D[t] = (a['Definition'] or [''])[0].strip(); g = random.Random(2026)
        seen = {i['input'] for i in a['Instances']}
        x = [i['input'] for i in a['Instances']]; y = [i['input'] for i in b['Instances'] if i['input'] not in seen]
        g.shuffle(x); g.shuffle(y); tr[t], te[t] = x[:128], y[:40]
    R = []
    add = lambda kind, ti, tc, head, x: R.append(dict(kind=kind, ti=ti, tc=tc, head=head, body=x))
    for t in TASKS:
        for x in tr[t]: add('train', t, t, D[t], x)
        for x in te[t]: add('goc', t, t, D[t], x)
    for fam in (SENT, NLI):
        for i in fam:
            for c in fam:
                if i != c:
                    for x in te[c][:30]: add('xungdot', i, c, D[i], x)
    for v in 'AB':
        for t in PARA[v]:
            for x in te[t][:30]: add('vietlai', t, t, PARA[v][t], x)
        for i in SENT:
            for c in SENT:
                if i != c:
                    for x in te[c][:15]: add('vietlai+xungdot', i, c, PARA[v][i], x)
    return D, R
def encoder(path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    P = {k: v.to(torch.bfloat16) for k, v in sd.items() if k.startswith('encoder.') or k == 'shared.weight'}
    P0 = 'encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight'
    def bucket(L):
        p = torch.arange(L); r = p[None] - p[:, None]; s = (r > 0).long() * 16; r = r.abs()
        big = 8 + (torch.log(r.float().clamp(min=1) / 8) / np.log(128 / 8) * 8).long()
        return s + torch.where(r < 8, r, big.clamp(max=15))
    rms = lambda x, w: x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * w
    def run(ids, mask):
        h = e = F.embedding(ids, P['shared.weight']); B, L = ids.shape
        bias = F.embedding(bucket(L), P[P0]).permute(2, 0, 1)[None]
        bias = bias + (~mask[:, None, None].bool()).to(bias.dtype) * -1e9
        for b in range(24):
            q = f'encoder.block.{b}.layer.'
            x = rms(h, P[q+'0.layer_norm.weight']); f = lambda n: F.linear(x, P[q+f'0.SelfAttention.{n}.weight']).view(B, L, 16, 64).transpose(1, 2)
            a = F.scaled_dot_product_attention(f('q'), f('k'), f('v'), attn_mask=bias.expand(B, -1, L, L).contiguous(), scale=1.0)
            h = h + F.linear(a.transpose(1, 2).reshape(B, L, 1024), P[q+'0.SelfAttention.o.weight'])
            x = rms(h, P[q+'1.layer_norm.weight'])
            h = h + F.linear(F.relu(F.linear(x, P[q+'1.DenseReluDense.wi.weight'])), P[q+'1.DenseReluDense.wo.weight'])
        return e.float(), rms(h, P['encoder.final_layer_norm.weight']).float()
    return run
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4)
    sp = spm.SentencePieceProcessor(os.environ['SPM']); D, R = rows()
    heads = sorted({r['head'] for r in R if r['head']})
    for h in heads: R.append(dict(kind='chi_chidan', ti='', tc='', head=h, body=''))
    lim = int(os.environ.get('LIMIT', 0)); R = R[::max(1, len(R)//lim)] if lim else R
    for r in R:
        s = (r['head'] + '\n' if r['head'] else '') + (r['body'] + '\nOutput: ' if r['body'] else '')
        ids = sp.encode(s)[:511] + [1]; r['ids'] = ids; r['ni'] = min(len(sp.encode(r['head'])), len(ids)) if r['head'] else 0
    run = encoder(os.environ['T5']); order = sorted(range(len(R)), key=lambda i: len(R[i]['ids']))
    out = np.zeros((len(R), 2, 2, 1024), np.float32); t0 = time.time(); k = 0   # [tang 0|24][chi dan|phan con lai]
    with torch.inference_mode():
        while k < len(order):
            L = len(R[order[min(k + 31, len(order) - 1)]]['ids']); bs = max(1, min(32, 6000 // L)); b = order[k:k+bs]; k += bs
            L = max(len(R[i]['ids']) for i in b); ids = torch.zeros(len(b), L, dtype=torch.long); m = torch.zeros(len(b), L); mi = torch.zeros(len(b), L)
            for j, i in enumerate(b): n = len(R[i]['ids']); ids[j, :n] = torch.tensor(R[i]['ids']); m[j, :n] = 1; mi[j, :R[i]['ni']] = 1
            for l, h in enumerate(run(ids, m)):
                for s, w in enumerate((mi, m - mi)): out[b, l, s] = ((h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)).numpy()
    print(len(R), 'cau', round(time.time() - t0, 1), 'giay', flush=True)
    np.save(OUT + '/emb.npy', out)
    json.dump([dict(kind=r['kind'], ti=r['ti'], tc=r['tc'], head=r['head'], body=r['body'], ni=r['ni'], n=len(r['ids'])) for r in R], open(OUT + '/rows.json', 'w'))
    json.dump(D, open(OUT + '/defs.json', 'w'))
