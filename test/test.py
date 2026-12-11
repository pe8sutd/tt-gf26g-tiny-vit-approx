# SPDX-FileCopyrightText: © 2026 pe8sutd
# SPDX-License-Identifier: Apache-2.0
"""Send digits to the tiny ViT over the UART and check the answer on the UART,
the 7-segment display and the uio digit pins against the reference model."""

import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

from vectors import VECTORS, image

BIT = 174                       # clocks per UART bit (57600 baud at 10 MHz)
BIT_SLOW = 1042                 # clocks per UART bit with ui[2] = 1 (9600 baud at 10 MHz)
SEG = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F]
GL = os.environ.get("GATES") == "yes"


def tokens(img):
    """Pixels in the order the chip expects: 16 tokens (4x4 patches, row by row), 16 pixels each."""
    out = []
    for t in range(16):
        ty, tx = divmod(t, 4)
        for k in range(16):
            py, px = divmod(k, 4)
            out.append(img[4 * ty + py][4 * tx + px])
    return out


def encode_pass(img, cls):
    bits = tokens(img) + [0, 0, 0]
    data = [1 | (cls << 1)]
    for n in range(0, 259, 7):
        data.append(sum(bits[n + m] << (m + 1) for m in range(7)))
    return data


class Uart:
    def __init__(self, dut, pin=3, bit=BIT):
        self.dut, self.pin, self.bit = dut, pin, bit

    def line(self, v):
        u = int(self.dut.ui_in.value)
        self.dut.ui_in.value = (u & ~(1 << self.pin)) | (v << self.pin)

    async def send(self, byte):
        self.line(0)
        await ClockCycles(self.dut.clk, self.bit)
        for i in range(8):
            self.line((byte >> i) & 1)
            await ClockCycles(self.dut.clk, self.bit)
        self.line(1)
        await ClockCycles(self.dut.clk, self.bit)

    async def recv(self, timeout):
        """Wait for a character on TXD (uio[1]) and return it."""
        n = 0
        while (int(self.dut.uio_out.value) >> 1) & 1:
            await ClockCycles(self.dut.clk, 8)
            n += 8
            assert n < timeout, "no answer from the chip"
        await ClockCycles(self.dut.clk, self.bit // 2)
        assert ((int(self.dut.uio_out.value) >> 1) & 1) == 0, "bad start bit"
        v = 0
        for i in range(8):
            await ClockCycles(self.dut.clk, self.bit)
            v |= ((int(self.dut.uio_out.value) >> 1) & 1) << i
        await ClockCycles(self.dut.clk, self.bit)
        assert (int(self.dut.uio_out.value) >> 1) & 1, "bad stop bit"
        return v


async def setup(dut):
    clock = Clock(dut.clk, 100, unit="ns")     # 10 MHz
    cocotb.start_soon(clock.start())
    dut.ena.value = 1
    dut.ui_in.value = 0b0000_1000               # UART idle high on ui[3], USB path, 57600 baud
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 20)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 20)


@cocotb.test()
async def test_digits(dut):
    await setup(dut)
    uart = Uart(dut)
    assert int(dut.uio_oe.value) == 0b1111_1010
    assert int(dut.uo_out.value) & 0x7F == 0, "display should be blank after reset"

    vecs = VECTORS[:2] if GL else VECTORS[:12]
    right = 0
    for n, (v, label, expect) in enumerate(vecs):
        img = image(v)
        for cls in range(10):
            for byte in encode_pass(img, cls):
                await uart.send(byte)
            if cls == 0:
                assert int(dut.uo_out.value) & 0x7F == 0x40, "display should show '-' while busy"
        ch = await uart.recv(timeout=20000)
        await ClockCycles(dut.clk, 2 * BIT)
        got = int(dut.uio_out.value) >> 4
        seg = int(dut.uo_out.value) & 0x7F
        dut._log.info(f"image {n}: label {label}, model {expect}, chip '{chr(ch)}' / pins {got} / seg {seg:02x}")
        assert ch == ord("0") + expect, f"UART answer {chr(ch)}, expected {expect}"
        assert got == expect, f"uio digit {got}, expected {expect}"
        assert seg == SEG[expect], f"7-segment {seg:02x}, expected {SEG[expect]:02x}"
        right += (expect == label)
    dut._log.info(f"{len(vecs)} images match the reference model; {right} agree with the MNIST label")


@cocotb.test()
async def test_pmod_uart(dut):
    """The same through the PMOD UART (uio[2] RX, uio[1] TX) with CTS flow control."""
    await setup(dut)
    dut.ui_in.value = 0b0000_0011               # RX from uio[2], obey CTS
    dut.uio_in.value = 0b0000_0101              # RXD idle high, CTS high = hold
    await ClockCycles(dut.clk, 2)
    uart = Uart(dut)

    def line(v):
        u = int(dut.uio_in.value)
        dut.uio_in.value = (u & ~0b100) | (v << 2)
    uart.line = line

    v, label, expect = VECTORS[1]
    img = image(v)
    rts_seen = False
    for cls in range(10):
        for byte in encode_pass(img, cls):
            await uart.send(byte)
            rts_seen |= bool((int(dut.uio_out.value) >> 3) & 1)
    assert rts_seen, "RTS never asked for a pause"
    for _ in range(50):
        await ClockCycles(dut.clk, 100)
        assert (int(dut.uio_out.value) >> 1) & 1, "chip sent while CTS was high"
    if not GL:
        dut._log.info(f"tx_wait={dut.user_project.tx_wait.value} digit={int(dut.uio_out.value) >> 4}")
    u = int(dut.uio_in.value)
    dut.uio_in.value = u & ~1                   # CTS low: go ahead
    ch = await uart.recv(timeout=4000)
    assert ch == ord("0") + expect
    dut._log.info(f"PMOD UART answer '{chr(ch)}' (expected {expect})")


@cocotb.test()
async def test_slow_baud(dut):
    """ui[2] = 1: the UART runs at clock / 1042 (9600 baud at 10 MHz), receiving and sending."""
    await setup(dut)
    dut.ui_in.value = 0b0000_1100               # ui[3] idle high, ui[2] = 1: 9600 baud, USB path
    await ClockCycles(dut.clk, 2)
    uart = Uart(dut, bit=BIT_SLOW)
    v, label, expect = VECTORS[2]
    img = image(v)
    for cls in range(10):
        for byte in encode_pass(img, cls):
            await uart.send(byte)
    ch = await uart.recv(timeout=40000)
    assert ch == ord("0") + expect, f"answer {ch}, expected {expect}"
    await ClockCycles(dut.clk, 2 * BIT_SLOW)    # uo[4] carries TXD until the stop bit ends
    assert int(dut.uo_out.value) & 0x7F == SEG[expect], "7-segment"
    assert int(dut.uio_out.value) >> 4 == expect, "uio digit"
    dut._log.info(f"9600 baud answer '{chr(ch)}' (expected {expect})")
