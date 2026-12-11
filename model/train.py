"""Train the approximate tiny ViT (quantisation-aware) and write model/weights.json.

Approximate-computing choices (all modelled exactly here, see golden.py):
  * pixels are 1 bit, so the patch-embedding "multiply" is a multiplexer (pixel ? We : 0)
  * score / value / classifier weights are signed powers of two, so every product is a
    multiplexer that picks a shifted copy of the operand (no multiplier)
  * activation: piecewise-linear (PWL) knee: 0 below 0, slope 1 up to 8, slope 1/4 up to 15
  * softmax: exp replaced by a PWL base-2 exponential, 2^i (1 + f/2) with f in {0, 1}
    (Mitchell's approximation); the 1.5x is a truncated shift-add z + (z >> 1)
  * softmax division removed: argmax is unchanged when every logit is scaled by 1 / sum(w)
"""
import gzip, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(int(os.environ.get('SEED', 1)))
np.random.seed(int(os.environ.get('SEED', 1)))
torch.set_num_threads(2)
D = '/home/claude/data'
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.json')


def L(f, off):
    return np.frombuffer(gzip.open(os.path.join(D, f)).read(), np.uint8, offset=off)


xtr = torch.tensor(L('train-images-idx3-ubyte.gz', 16).reshape(-1, 1, 28, 28), dtype=torch.float32) / 255
ytr = torch.tensor(L('train-labels-idx1-ubyte.gz', 8).astype(np.int64))
xte = torch.tensor(L('t10k-images-idx3-ubyte.gz', 16).reshape(-1, 1, 28, 28), dtype=torch.float32) / 255
yte = torch.tensor(L('t10k-labels-idx1-ubyte.gz', 8).astype(np.int64))

SS, VS = 4, 3          # score: half-steps = acc >> SS (0..9); value = acc >> VS clipped to -8..7
HK, HMAX = 8, 15       # PWL activation knee and ceiling


def binarise(x):
    return (F.interpolate(x, size=(16, 16), mode='area') > 0.35).float()


def augment(x):
    n = x.shape[0]
    a = (torch.rand(n) - .5) * 0.35                  # +-10 degrees
    s = 1 + (torch.rand(n) - .5) * 0.25
    sh = (torch.rand(n) - .5) * 0.2                  # shear
    t = (torch.rand(n, 2) - .5) * 0.22               # +-3 px
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0] = torch.cos(a) * s; th[:, 0, 1] = -torch.sin(a) * s + sh; th[:, 0, 2] = t[:, 0]
    th[:, 1, 0] = torch.sin(a) * s; th[:, 1, 1] = torch.cos(a) * s; th[:, 1, 2] = t[:, 1]
    g = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, g, align_corners=False)


def tokens(img):                                     # [B,1,16,16] -> [B,16 tokens,16 px]
    return img.view(-1, 4, 4, 4, 4).permute(0, 1, 3, 2, 4).reshape(-1, 16, 16)


def ste(x, q):
    return x + (q - x).detach()


def rnd(x, lo, hi):
    return ste(x, x.round().clamp(lo, hi))


def pow2(x, kmax):
    """Signed power of two (or 0): what a shift multiplexer can multiply by."""
    a = x.abs()
    k = torch.log2(a.clamp(min=1e-6)).round().clamp(0, kmax)
    q = torch.where(a < 0.6, torch.zeros_like(x), torch.sign(x) * 2 ** k)
    return ste(x, q)


def floor_ste(x):
    return ste(x, torch.floor(x))


def pwl_act(e):
    y = torch.where(e < 0, torch.zeros_like(e), torch.where(e < HK, e, HK + (e - HK) / 4))
    yq = torch.where(e < 0, torch.zeros_like(e), torch.where(e < HK, e, HK + torch.floor((e - HK) / 4)))
    return ste(y, yq.clamp(max=HMAX)).clamp(max=HMAX)


P = {
    'We': torch.randn(16, 16) * 1.5, 'R': torch.randn(4, 16) * 1.5, 'C': torch.randn(4, 16) * 1.5,
    'u': torch.randn(16) * 2, 'su': torch.zeros(1), 'M': torch.randn(8, 16) * 2, 'bv': torch.zeros(8),
    'G': torch.randn(10, 8) * 3, 'b': torch.zeros(10), 'alpha': torch.tensor([0.02])}
for v in P.values():
    v.requires_grad_(True)


def qparams(quant):
    if not quant:
        return {k: v for k, v in P.items()}
    return {'We': rnd(P['We'], -8, 7), 'R': rnd(P['R'], -16, 15), 'C': rnd(P['C'], -16, 15),
            'u': pow2(P['u'], 4), 'su': rnd(P['su'], -128, 127), 'M': pow2(P['M'], 4),
            'bv': rnd(P['bv'], -128, 127), 'G': pow2(P['G'], 5), 'b': rnd(P['b'], -32, 31), 'alpha': P['alpha']}


def forward(img, q, quant):
    p = tokens(img)
    pos = (q['R'][:, None, :] + q['C'][None, :, :]).reshape(16, 16)
    e = p @ q['We'].T + pos                          # [B,16,16]
    h = pwl_act(e) if quant else torch.where(e < HK, F.relu(e), HK + (e - HK) / 4).clamp(max=HMAX)
    a = h @ q['u'] + q['su']                         # [B,16]
    sc = (a / 2 ** SS).clamp(0, 9)
    w_s = 2 ** (sc / 2)                              # smooth stand-in
    if quant:
        sq = torch.floor(a / 2 ** SS).clamp(0, 9)
        wq = 2 ** torch.floor(sq / 2) * (1 + 0.5 * (sq % 2))
        w = ste(w_s, wq)
        v = floor_ste((h @ q['M'].T + q['bv']) / 2 ** VS).clamp(-8, 7)
    else:
        w = w_s
        v = ((h @ q['M'].T + q['bv']) / 2 ** VS).clamp(-8, 7)
    z = v @ q['G'].T + q['b']                        # [B,16,10]
    logits = q['b'] + (w[:, :, None] * z).sum(1)
    W = w.sum(1, keepdim=True) + 1
    return logits / W * q['alpha'].abs() * 8


xte_b = binarise(xte)
xva_b, yva = binarise(xtr[55000:]), ytr[55000:]
xtr, ytr = xtr[:55000], ytr[:55000]


def evaluate(quant, x=None, y=None):
    x = xva_b if x is None else x; y = yva if y is None else y
    with torch.no_grad():
        q = qparams(quant)
        return (forward(x, q, quant).argmax(1) == y).float().mean().item()


opt = torch.optim.Adam(P.values(), lr=0.03)
EP_F, EP_Q = int(os.environ.get('EPF', 6)), int(os.environ.get('EPQ', 14))
best, bestP = 0, None
for ep in range(EP_F + EP_Q):
    quant = ep >= EP_F
    import math
    lr = 0.03 * (0.5 + 0.5 * math.cos(math.pi * ep / EP_F)) + 0.002 if not quant else \
         0.004 * (0.5 + 0.5 * math.cos(math.pi * (ep - EP_F) / EP_Q)) + 0.0002
    for g in opt.param_groups: g['lr'] = lr
    t0 = time.time()
    perm = torch.randperm(55000)
    xa = binarise(torch.cat([augment(xtr[perm[:40000]]), xtr[perm[40000:]]]))
    ya = torch.cat([ytr[perm[:40000]], ytr[perm[40000:]]])
    perm2 = torch.randperm(55000)
    xa, ya = xa[perm2], ya[perm2]
    for i in range(0, 55000, 128):
        q = qparams(quant)
        loss = F.cross_entropy(forward(xa[i:i + 128], q, quant), ya[i:i + 128])
        opt.zero_grad(); loss.backward(); opt.step()
    acc = evaluate(quant)
    print(f'ep {ep} quant {quant} loss {loss.item():.3f} val {acc:.4f} ({time.time() - t0:.0f}s)', flush=True)
    if quant and acc > best:
        best, bestP = acc, {k: v.detach().clone() for k, v in P.items()}

for k in P: P[k].data = bestP[k]
with torch.no_grad():
    q = qparams(True)
out = {k: (q[k].round().long().tolist() if q[k].numel() > 1 else int(q[k].round().item()))
       for k in ('We', 'R', 'C', 'u', 'su', 'M', 'bv', 'G', 'b')}
out.update(SS=SS, VS=VS, HK=HK, HMAX=HMAX)
json.dump(out, open(OUT, 'w'))
print('best quantised val accuracy', best, 'test', evaluate(True, xte_b, yte), '->', OUT)
