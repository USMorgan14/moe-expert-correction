# How well can the CPU worker guess layer l+1's top-gated experts while it is idle after layer l?
# Uses the reference capture (Q4_K_M on the CPU): expert inputs X, gates W and expert ids of every layer and token.
import sys, types, json
import numpy as np
sys.modules['yaml'] = types.ModuleType('yaml')
sys.path.insert(0, r'E:\llama.cpp-killtests\gguf-py')
from gguf import GGUFReader

CAP = r'E:\llama.cpp-killtests\kt-work\capture.bin'
META = r'E:\llama.cpp-killtests\kt-work\capture.json'
Q4 = r'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf'
FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 4   # first corrected layer

hdr = np.fromfile(CAP, dtype=np.int32, count=7)
NL, NE, NX, NU, NT, NV = (int(v) for v in hdr[1:])
print(f'layers {NL}, n_embd {NE}, experts {NX}, used {NU}, tokens {NT}, validate {NV}')
mm = np.memmap(CAP, dtype=np.uint8, mode='r')
off = 28
X, P, Ids, W = [], [], [], []
for l in range(NL):
    X.append(np.frombuffer(mm, np.float16, NT * NE, off).reshape(NT, NE)); off += NT * NE * 2
    P.append(np.frombuffer(mm, np.float32, NT * NX, off).reshape(NT, NX)); off += NT * NX * 4
    Ids.append(np.frombuffer(mm, np.int32, NT * NU, off).reshape(NT, NU)); off += NT * NU * 4
    W.append(np.frombuffer(mm, np.float32, NT * NU, off).reshape(NT, NU)); off += NT * NU * 4
    off += NT * 4 * 3 + NV * NU * NE * 4 + NV * NE * 4
assert off == len(mm), (off, len(mm))

meta = json.load(open(META))
doc_start = np.zeros(NT, bool)
pos = 0
for d in meta['Docs']:
    doc_start[pos] = True
    pos += len(d['Tokens'])
print('docs', [len(d['Tokens']) for d in meta['Docs']], 'sum', pos)

r = GGUFReader(Q4)
T = {t.name: t for t in r.tensors}
R = [np.asarray(T[f'blk.{l}.ffn_gate_inp.weight'].data, np.float32).reshape(NX, NE) for l in range(NL)]
G = [np.asarray(T[f'blk.{l}.post_attention_norm.weight'].data, np.float32).reshape(NE) for l in range(NL)]

def topk(a, k):
    return np.argpartition(-a, k - 1, axis=1)[:, :k]

# sanity: the router applied to the captured input reproduces the captured probabilities and ids
for l in (5, 20, 39):
    lg = X[l].astype(np.float32) @ R[l].T
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    same = np.mean([set(a) == set(b) for a, b in zip(topk(lg, NU), Ids[l])])
    print(f'layer {l}: max |p - P| {np.abs(p - P[l]).max():.2e}, top-{NU} sets equal {same:.4f}')

# the actual top-r experts of each layer, by gate
order = [np.argsort(-W[l], axis=1) for l in range(NL)]
def actual(l, rr):
    return np.take_along_axis(Ids[l], order[l][:, :rr], axis=1)

Ks = (2, 3, 4, 5, 6, 8, 10, 12)
def recall(pred_sets, act):
    # fraction of the actual experts found in the predicted set
    hit = 0
    for ps, a in zip(pred_sets, act):
        s = set(ps.tolist())
        hit += sum(1 for e in a if e in s)
    return hit / act.size

valid_prev = ~doc_start  # token t-1 exists in the same document
res = {}
for rr in (2, 3):
    rows = {name: {k: [] for k in Ks} for name in ('cross', 'cross_gamma', 'cross2', 'prev_token', 'union')}
    for l in range(FIRST + 1, NL):
        act = actual(l, rr)
        x = X[l - 1].astype(np.float32)
        lg_c = x @ R[l].T
        lg_g = (x / G[l - 1] * G[l]) @ R[l].T
        lg_c2 = X[l - 2].astype(np.float32) @ R[l].T if l - 2 >= FIRST else None
        for k in Ks:
            rows['cross'][k].append(recall(topk(lg_c, k), act))
            rows['cross_gamma'][k].append(recall(topk(lg_g, k), act))
            if lg_c2 is not None:
                rows['cross2'][k].append(recall(topk(lg_c2, k), act))
            pv = topk(np.vstack([P[l][:1], P[l][:-1]]), k)
            m = valid_prev
            rows['prev_token'][k].append(recall(pv[m], act[m]))
            # half from each predictor
            ka, kb = (k + 1) // 2, k // 2
            ua = topk(lg_g, ka); ub = topk(np.vstack([P[l][:1], P[l][:-1]]), max(kb, 1))
            un = [np.unique(np.concatenate([a, b]))[:k] for a, b in zip(ua, ub)]
            rows['union'][k].append(recall(un, act))
    print(f'\nrecall of the actual top-{rr} experts (by gate), layers {FIRST + 1}-{NL - 1}, mean over layers')
    print('predictor     ' + ''.join(f'  K={k:<4}' for k in Ks))
    for name, d in rows.items():
        print(f'{name:<13} ' + ''.join(f'  {np.mean(d[k]):.3f} ' if d[k] else '    -   ' for k in Ks))
    res[rr] = rows

# per-layer view of the best simple predictor at K = 4, r = 3
print('\nper layer, cross_gamma K=4, r=3:')
print(' '.join(f'{l}:{v:.2f}' for l, v in zip(range(FIRST + 1, NL), res[3]['cross_gamma'][4])))
