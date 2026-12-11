# MicroPython for the RP2040 on the Tiny Tapeout demo board: USB serial <-> chip UART.
# ui[3] = RX of the chip (RP2040 GPIO12 = UART0 TX), uo[4] = TX of the chip (GPIO13 = UART0 RX).
# The chip runs at 10 MHz, so its UART is 57600 baud (clock / 174).
#
# The web page (pad/index.html) and pad/send_digit.py paste this file into the
# board's REPL themselves.  To run it by hand:  mpremote run pad/tt_bridge.py
#
# PC -> board:  "V" + 256 characters 0/1 (16 rows of 16 pixels, 1 = ink) + newline
# board -> PC:  "DIGIT n", or "VIT ERROR ..." lines
import sys, time
from machine import UART, Pin

try:
    from ttboard.demoboard import DemoBoard
    from ttboard.mode import RPMode
    tt = DemoBoard.get()
    tt.shuttle.tt_um_pe8sutd_tiny_vit_approx.enable()
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.ui_in.value = 0x08            # ui[3] idle high; ui[0] = 0: RX on ui[3]; ui[2] = 0: clk / 174
    tt.clock_project_PWM(10_000_000)
    tt.reset_project(True)
    time.sleep_ms(10)
    tt.reset_project(False)
except Exception as e:
    print("VIT ERROR setup:", e)

uart = UART(0, baudrate=57600, tx=Pin(12), rx=Pin(13), timeout=10)


def frame(bits):
    """Ten passes (class 0..9): header 1 | class << 1, then 37 bytes of 7 pixels << 1."""
    px = []
    for t in range(16):                      # token = 4x4 patch, row by row
        ty, tx = t // 4, t % 4
        for k in range(16):
            r, c = 4 * ty + k // 4, 4 * tx + k % 4
            px.append(1 if bits[16 * r + c] == "1" else 0)
    px += [0, 0, 0]
    body = bytearray()
    for n in range(0, 259, 7):
        v = 0
        for m in range(7):
            v |= px[n + m] << (m + 1)
        body.append(v)
    out = bytearray()
    for c in range(10):
        out.append(1 | c << 1)
        out.extend(body)
    return out


print("VIT READY")
while True:
    line = sys.stdin.readline().strip()
    if not line.startswith("V") or len(line) != 257:
        continue
    while uart.any():
        uart.read()
    uart.write(frame(line[1:]))      # 380 bytes: about 66 ms at 57600 baud
    t0 = time.ticks_ms()
    ans = None
    while ans is None and time.ticks_diff(time.ticks_ms(), t0) < 2000:
        b = uart.read(1)
        # uo[4] is also display segment E: ignore the noise it makes between answers
        if b and 0x30 <= b[0] <= 0x39:
            ans = b[0] - 0x30
    print("DIGIT %d" % ans if ans is not None else "VIT ERROR no answer from the chip")
