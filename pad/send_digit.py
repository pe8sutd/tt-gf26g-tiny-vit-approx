#!/usr/bin/env python3
"""Send a 16x16 digit to the chip from the command line (pyserial).

    python3 pad/send_digit.py PORT [--adapter] [--baud 57600] [--test N]

Without --adapter, PORT is the demo board's USB serial port: the RP2040 bridge
(tt_bridge.py) is pasted into its MicroPython first.  With --adapter, PORT is a
3.3 V USB-UART adapter on the uio PMOD (ui[0] = 1), bytes go straight to the chip.
--test N sends MNIST test image N from test/vectors.py; otherwise a drawn '7'.
"""
import argparse, os, sys, time
import serial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "test"))
from vectors import VECTORS, image                     # noqa: E402

SEVEN = ["................", "................", "...##########...", "...##########...",
         "..........###...", ".........###....", "........###.....", "........##......",
         ".......###......", ".......##.......", "......###.......", "......##........",
         ".....###........", ".....##.........", "................", "................"]


def frame(img):
    px = [img[4 * (t // 4) + k // 4][4 * (t % 4) + k % 4] for t in range(16) for k in range(16)] + [0, 0, 0]
    body = bytes(sum(px[n + m] << (m + 1) for m in range(7)) for n in range(0, 259, 7))
    return b"".join(bytes([1 | c << 1]) + body for c in range(10))


ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("--adapter", action="store_true")
ap.add_argument("--baud", type=int, default=57600)
ap.add_argument("--test", type=int)
a = ap.parse_args()
img = image(VECTORS[a.test][0]) if a.test is not None else [[int(ch == "#") for ch in r] for r in SEVEN]
for r in img:
    print("".join("#" if v else "." for v in r))

if a.adapter:
    with serial.Serial(a.port, a.baud, timeout=2) as s:
        s.reset_input_buffer()
        s.write(frame(img))
        t0 = time.time()
        while time.time() - t0 < 2:
            b = s.read(1)
            if b and b"0" <= b <= b"9":
                print("chip says", b.decode())
                break
        else:
            print("no answer")
else:
    with serial.Serial(a.port, 115200, timeout=1) as s:
        s.write(b"\x03\x03\x05" + open(os.path.join(HERE, "tt_bridge.py"), "rb").read().replace(b"\n", b"\r") + b"\x04")
        t0 = time.time()
        while time.time() - t0 < 15 and b"VIT READY" not in s.readline():
            pass
        s.write(b"V" + "".join(str(v) for r in img for v in r).encode() + b"\n")
        t0 = time.time()
        while time.time() - t0 < 5:
            line = s.readline().decode(errors="replace").strip()
            if line.startswith(("DIGIT", "VIT ERROR")):
                print(line)
                break
