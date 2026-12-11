<!---
This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

A tiny **Vision Transformer (ViT)** recognises a handwritten digit (0 to 9). You draw the digit on a web
page on the PC. The page sends it over a UART, and the chip shows the answer on the 7-segment display and
sends it back as an ASCII character.

This version is built with **approximate computing**, following the hardware-oriented approach of
T. H. Teo, *A Quick Understanding of Artificial Neural Network in Preparation for Integrated Circuits
Design* (SSRN 5384544, 2025): quantisation, fixed-point integers, multiplexers in place of multipliers and
piecewise-linear (PWL) functions in place of nonlinear ones. **The chip contains no multiplier.**

### The network

The drawing is reduced to 16 × 16 black and white pixels, the same way MNIST digits are prepared. It is
cut into 16 patches of 4 × 4 pixels, and each patch is one **token**.

| Step | Computation (integers only) | Approximation in hardware |
|---|---|---|
| Patch + position embedding, 16 channels | e[t][j] = Σ_k (p[t][k] ? We[j][k] : 0) + R[row][j] + C[col][j] | 1-bit pixel: the multiply is a **multiplexer** |
| Activation | h = 0 (e < 0), e (e < 8), min(15, 8 + (e − 8) >> 2) | **PWL** knee and ceiling (3 segments) |
| CLS attention score | sh_t = clamp((u · h_t + su) >> 4, 0, 9), in half steps | u = ±2^k: **shift multiplexer** |
| Value, 8 channels | v[t][i] = clamp((M[i] · h_t + bv[i]) >> 3, −8, 7) | M = ±2^k: shift multiplexer |
| Softmax exponential | w_t = 2^(sh>>1) · (1 + (sh & 1)/2) | **PWL 2^x** (Mitchell): z' = z + (z >> 1), then a shift |
| Classifier | logit[c] = b[c] + Σ_t w_t · (b[c] + G[c] · v_t) | G = ±2^k: shift multiplexer |
| Softmax division | removed: it scales every class alike | argmax only |

The network was trained on MNIST with quantisation-aware training that models every one of these
approximations exactly (`model/train.py`). It recognises **83.5 %** of the 10,000 MNIST test digits after
reduction to 16 × 16 binary, against 84.7 % for the earlier exact-multiplier version of this design, so the
approximations cost about one point of accuracy. Real handwriting on the pad may score lower.

### The hardware

- **No image memory.** The chip keeps only the patch it is working on, plus the next one as it arrives.
  The PC sends the drawing 10 times, once per class (380 bytes, 66 ms at 57,600 baud). In each pass the
  chip computes the score of one class.
- **Shift-multiplexer MAC.** Each power-of-two weight is a 4-bit code {sign, e}: a multiplexer picks
  h << (e − 1) and one adder adds or subtracts it, one weight per clock. While it works on channel j, a
  second adder builds h for channel j+1, one pixel per clock, through the PWL activation.
- **PWL softmax.** An odd half-step score costs one shift-add (z + z >> 1); the integer part is a bit
  offset when z' is added into the serial logit.
- **Serial logit.** The logit and the best logit rotate through 18-bit rings, one bit per clock. A 1-bit
  adder and a 1-bit comparator update them.

### UART protocol (8N1, clock / 174: 57,600 baud at 10 MHz; with ui[2] = 1, clock / 1042: 9,600 baud)

Each byte's first bit on the line (bit 0) says what kind of byte it is:

- `bit0 = 1`: **pass header**. Bits 4..1 hold the class c (0 to 9).
- `bit0 = 0`: bits 1 to 7 carry **seven pixels**.

One pass is the header followed by 37 pixel bytes, 256 pixels in all, sent token by token. Tokens go
row by row through the 4 × 4 patches, and pixels go row by row inside each patch. The last byte holds 3
padding bits. Send passes for classes 0 to 9 in order. After the last pass the chip answers with one
character, `'0'` to `'9'`.

### Pins

| Pin | Use |
|---|---|
| ui[3] / uo[4] | UART RX / TX to the RP2040 on the demo board (Tiny Tapeout "UART to USB" pinout). uo[4] is also segment E. It carries TX only while the answer is sent (about 0.2 ms). |
| uio[0..3] | PMOD UART, Tiny Tapeout pinout, top row: CTS (in), TXD (out), RXD (in), RTS (out, high = busy computing) |
| ui[0] | RX source: 0 = ui[3] (USB through the RP2040), 1 = uio[2] (PMOD) |
| ui[1] | 1 = obey CTS on uio[0] (low = go) before sending the answer |
| uo[0..6], uo[7] | 7-segment display; shows `-` while an image comes in. The decimal point toggles on every result. |
| uio[4..7] | The recognised digit in binary |

## How to test

**With the demo board (USB):**

1. Select the project, set the clock to 10 MHz and leave all `ui` inputs at 0. The web page does this for
   you through the bridge.
2. Open `pad/index.html` from the project repository in Chrome or Edge. Choose **Demo board USB** and
   press **Connect chip**, then pick the board's serial port. The page pastes a small MicroPython bridge
   (`pad/tt_bridge.py`) into the RP2040. The bridge forwards the image to the chip's UART on
   ui[3]/uo[4] at 57,600 baud.
3. Draw a digit. The page shows:
   - the 16 × 16 tokens it sent, shaded by the model's attention;
   - the UART bytes;
   - the chip's answer next to its own copy of the model, with all 10 class scores.

   The board's 7-segment display shows the digit.

**With a USB-UART adapter (3.3 V) on the uio PMOD:** set ui[0] = 1 (and ui[1] = 1 if the adapter uses
CTS/RTS). On the page, choose **USB-UART adapter** and 57,600 baud (ui[2] = 0) or 9,600 baud
(ui[2] = 1) at a 10 MHz clock.

**From a terminal:** `python3 pad/send_digit.py PORT [--adapter] [--test N]` sends a test digit with
pyserial.

The page also works without a chip. It runs the same bit-exact approximate model, so you can try it straight away.

At a different clock, the baud rate is clock / 174. For example, 20 MHz gives 115,200 baud.

## External hardware

None with the Tiny Tapeout demo board: the PC talks to the chip through the board's USB port and the
RP2040. You can also use a 3.3 V USB-UART adapter on the uio PMOD (top row), optionally with RTS/CTS
flow control.
