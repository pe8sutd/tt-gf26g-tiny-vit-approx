"""Bit-exact reference model of the approximate tiny ViT chip (integer arithmetic only).

Approximations (as in the chip):
  * 1-bit pixels: pixel x weight is a multiplexer (pixel ? We : 0)
  * u, M, G are signed powers of two (or 0): each product is a shift picked by a multiplexer
  * PWL activation: h = 0 (e < 0), e (e < HK), min(HMAX, HK + (e - HK) >> 2)
  * PWL softmax exponential: score in half steps sh = 0..9, weight 2^(sh >> 1) * (1 + (sh & 1) / 2),
    applied as z' = z + (z >> 1) when sh is odd, then shifted left by sh >> 1
  * no softmax division (argmax is unchanged)
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path=os.path.join(HERE, 'weights.json')):
    q = json.load(open(path))
    return {k: (np.array(v, dtype=np.int64) if isinstance(v, list) else v) for k, v in q.items()}


def tokens(img):
    """16x16 0/1 image -> (16 tokens, 16 pixels); token t = (row t//4, col t%4) of 4x4 patches."""
    img = np.asarray(img, dtype=np.int64).reshape(4, 4, 4, 4)       # ty, py, tx, px
    return img.transpose(0, 2, 1, 3).reshape(16, 16)


def pwl_act(e, hk, hmax):
    return np.where(e < 0, 0, np.where(e < hk, e, np.minimum(hmax, hk + ((e - hk) >> 2))))


def forward(img, q):
    p = tokens(img)
    pos = (q['R'][:, None, :] + q['C'][None, :, :]).reshape(16, -1)  # [t][j]
    e = p @ q['We'].T + pos                                           # mux-add embedding
    h = pwl_act(e, q['HK'], q['HMAX'])
    sh = np.clip((h @ q['u'] + q['su']) >> q['SS'], 0, 9)             # score, half steps
    v = np.clip((h @ q['M'].T + q['bv']) >> q['VS'], -8, 7)           # [t][i]
    z = v @ q['G'].T + q['b'][None, :]                                # [t][c]
    z = np.where((sh & 1)[:, None] == 1, z + (z >> 1), z)            # PWL 2^x: x1.5 on odd half steps
    logits = q['b'] + (z << (sh >> 1)[:, None]).sum(0)
    return dict(e=e, h=h, s=sh, v=v, z=z, logits=logits, digit=int(np.argmax(logits)))


def encode_pass(img, cls):
    """Bytes of one pass: header (bit0 = 1, bits 4..1 = class) + 37 bytes of 7 pixels (bit0 = 0)."""
    bits = list(tokens(img).reshape(-1)) + [0, 0, 0]
    out = [1 | (cls << 1)]
    for n in range(0, 259, 7):
        b = 0
        for m in range(7):
            b |= int(bits[n + m]) << (m + 1)
        out.append(b)
    return bytes(out)


def encode_image(img):
    return b''.join(encode_pass(img, c) for c in range(10))
