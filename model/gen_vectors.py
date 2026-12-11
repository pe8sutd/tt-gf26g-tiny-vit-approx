"""Write test/vectors.py: MNIST test digits (16x16 binary) with the reference model's answer."""
import gzip, os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import golden
D = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/data'
x = np.frombuffer(gzip.open(os.path.join(D, 't10k-images-idx3-ubyte.gz')).read(), np.uint8, offset=16).reshape(-1, 28, 28) / 255
y = np.frombuffer(gzip.open(os.path.join(D, 't10k-labels-idx1-ubyte.gz')).read(), np.uint8, offset=8)


def area16(im):  # same as torch interpolate(mode="area") 28 -> 16
    lo = lambda i: (i * 28) // 16; hi = lambda i: -((-(i + 1) * 28) // 16)
    return np.array([[im[lo(r):hi(r), lo(c):hi(c)].mean() for c in range(16)] for r in range(16)])


q = golden.load()
idx = [0, 1, 2, 3, 4, 7, 11, 15, 18, 61, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509]
L = ['"""Test images: 16x16 binary MNIST test digits with the reference model\'s answer (model/golden.py)."""', 'VECTORS = [']
for i in idx:
    b = (area16(x[i]) > 0.35).astype(int)
    v = int(''.join(map(str, b.ravel())), 2)
    L.append(f'    (0x{v:064x}, {y[i]}, {golden.forward(b, q)["digit"]}),   # mnist test #{i}')
L += [']', '', '', 'def image(v):', '    """Rows of the 16x16 image, MSB of each 16-bit row = left pixel."""',
      '    rows = [(v >> (16 * (15 - r))) & 0xFFFF for r in range(16)]',
      '    return [[(rows[r] >> (15 - c)) & 1 for c in range(16)] for r in range(16)]', '']
open(os.path.join(here, '..', 'test', 'vectors.py'), 'w').write('\n'.join(L))
print('\n'.join(L[2:22]))
