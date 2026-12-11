![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg)

# Approximate Tiny ViT: a multiplier-free Vision Transformer digit recogniser for Tiny Tapeout GF 26g

Draw a digit on a web page. The PC sends it over UART to a tiny **Vision Transformer** on a GF180 Tiny
Tapeout chip, built with approximate computing (multiplexer multiplies, piecewise-linear activation and
softmax, no multiplier), and the answer lights the 7-segment display and comes back to the page.

- [Project documentation (datasheet page)](docs/info.md)
- **Web page:** [pad/index.html](pad/index.html). Open it in Chrome or Edge. It talks to the chip with Web
  Serial, and without a chip it runs the same integer model itself.

| Folder | Contents |
|---|---|
| `src/` | Verilog: `project.v` (top, pins, protocol), `vit_core.v` (the transformer), `vit_rom.v` (weights, generated), `uart_rx_tx.v`, `seg7.v` |
| `test/` | cocotb testbench. It sends MNIST digits over the UART and checks the answer on the UART, the display and the uio pins, and also tests the PMOD UART with CTS/RTS. |
| `model/` | `train.py` (quantisation-aware training of the approximations), `golden.py` (bit-exact reference model), `gen_vectors.py` (test vectors), `gen_rom.py` (weights to Verilog), `gen_pad.py` (weights to the web page), `weights.json` |
| `pad/` | `index.html` (drawing pad, 7-segment view, UART log, scores), `tt_bridge.py` (MicroPython USB-to-UART bridge for the demo board's RP2040), `send_digit.py` (command line) |

## Network

| Item | Value |
|---|---|
| Input | 16 × 16 binary image, 16 tokens of 4 × 4 pixels |
| Patch + position embedding | 16 channels, multiplexer "multiplies" (1-bit pixels); 2-D position embedding |
| Activation | piecewise linear: 0, slope 1 up to 8, slope 1/4 up to 15 |
| Attention | one layer, CLS-token query, PWL base-2 softmax (2^i(1 + f/2), 10 levels), 8 value channels |
| Score, value and classifier weights | signed powers of two: shift multiplexers, no multiplier |
| Classifier | linear, 10 classes, softmax division removed |
| Accuracy | 83.5 % on the 10,000 MNIST test digits (16 × 16 binary); exact-multiplier version: 84.7 % |

Reference for the approximate-computing approach: T. H. Teo, *A Quick Understanding of Artificial Neural
Network in Preparation for Integrated Circuits Design*, SSRN 5384544 (2025).

The Verilog was checked against `model/golden.py`: 60 MNIST test digits in a core simulation and 12
digits end to end through the UART in the cocotb testbench, which also tests the PMOD UART with
CTS/RTS and the 9,600-baud setting (ui[2] = 1). Every answer matched.

## Interface

| Path | Pins | Speed |
|---|---|---|
| UART to USB (demo board RP2040) | ui[3] = RX, uo[4] = TX | clock / 174 (57,600 baud at 10 MHz); ui[2] = 1: clock / 1042 (9,600 baud) |
| UART PMOD with optional flow control | uio[0] CTS, uio[1] TXD, uio[2] RXD, uio[3] RTS; ui[0] = 1 selects it, ui[1] = 1 obeys CTS | same |
| 7-segment | uo[7:0] | the digit, `-` while busy |
| Digit | uio[7:4] | binary |

## What is Tiny Tapeout?

Tiny Tapeout is an educational project that aims to make it easier and cheaper than ever to get your
digital and analog designs manufactured on a real chip. See https://tinytapeout.com.
