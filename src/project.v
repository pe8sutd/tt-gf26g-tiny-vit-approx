/*
 * Copyright (c) 2026 pe8sutd
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tiny ViT handwritten digit recogniser for Tiny Tapeout GF 26g.
 * PC (web page) --UART--> 16x16 drawing --> tiny Vision Transformer --> 7-segment + UART.
 *
 * UART pins (Tiny Tapeout pinout spec):
 *   UART to USB (demo board RP2040):  ui[3] = RX, uo[4] = TX
 *   57600 baud at a 10 MHz clock (clock / 174), 8N1
 *   UART PMOD, top row of uio:        uio[0] = CTS (in), uio[1] = TXD, uio[2] = RXD, uio[3] = RTS (out)
 */
`default_nettype none

module tt_um_pe8sutd_tiny_vit_approx (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock, 10 MHz
    input  wire       rst_n     // reset_n - low to reset
);
    wire sel_pmod = ui_in[0];            // 0: RX from ui[3] (USB), 1: RX from uio[2] (PMOD)
    wire flow_en  = ui_in[1];            // 1: wait for CTS (uio[0] low) before sending
    wire rxd      = sel_pmod ? uio_in[2] : ui_in[3];
    wire cts_n    = uio_in[0];
    wire slow     = ui_in[2];            // 0: clock / 174 (57600 baud), 1: clock / 1042 (9600 baud)

    wire       rx_bit, rx_stb, rx_busy, txd, tx_busy;
    wire [2:0] rx_idx;
    wire [3:0] digit;
    wire       done, busy;
    wire       tx_go;

    uart_rx_tx u_uart (
        .clk(clk), .rst_n(rst_n), .rxd(rxd), .slow(slow), .txd(txd), .tx_busy(tx_busy),
        .rx_bit(rx_bit), .rx_stb(rx_stb), .rx_idx(rx_idx), .rx_busy(rx_busy),
        .tx_start(tx_go), .tx_digit(digit)
    );

    // ------------------------------------------------------------ protocol
    // Every byte: bit 0 (first on the line) = 1: pass header, bits 4..1 = class,
    //             bit 0 = 0: bits 1..7 are seven pixels.
    // A pass is the header followed by 37 pixel bytes (256 pixels, token by
    // token; a token is one 4x4 patch, row by row).  The PC sends ten passes,
    // class 0 to 9, and the chip answers '0'..'9' after the last one.
    reg       is_hdr;
    reg [3:0] cls;
    reg       valid, active, beat, tx_wait;
    wire      start = rx_stb && is_hdr && (rx_idx == 3'd7);

    always @(posedge clk) begin
        if (!rst_n) begin
            is_hdr  <= 1'b0;
            cls     <= 4'd0;
            valid   <= 1'b0;
            active  <= 1'b0;
            beat    <= 1'b0;
            tx_wait <= 1'b0;
        end else begin
            if (rx_stb && rx_idx == 3'd0) is_hdr <= rx_bit;
            if (rx_stb && is_hdr && rx_idx >= 3'd1 && rx_idx <= 3'd4) cls <= {rx_bit, cls[3:1]};
            if (start && cls == 4'd0) begin
                valid  <= 1'b0;
                active <= 1'b1;
            end else if (done) begin
                valid  <= 1'b1;
                active <= 1'b0;
                beat   <= ~beat;
            end
            // answer after the stop bit of the last byte, when CTS allows
            if (done)       tx_wait <= 1'b1;
            else if (tx_go) tx_wait <= 1'b0;
        end
    end
    assign tx_go = tx_wait && !rx_busy && !tx_busy && !(flow_en && cts_n);

    vit_core u_vit (
        .clk(clk), .rst_n(rst_n), .start(start), .cls(cls),
        .pix_stb(rx_stb && !is_hdr && rx_idx != 3'd0), .pix(rx_bit),
        .digit(digit), .done(done), .busy(busy)
    );

    // -------------------------------------------------------------- outputs
    // 7-segment: the digit, '-' while an image is coming in, decimal point
    // flips on every result.  uo[4] (segment E) is also the RP2040's UART RX:
    // it carries TXD while the answer is sent (about 90 us, invisible).
    wire [6:0] seg;
    seg7 u_seg7 (.digit(digit), .on(valid), .seg(seg));
    wire [6:0] disp = active ? 7'b1000000 : seg;
    assign uo_out[6:0] = {disp[6:5], tx_busy ? txd : disp[4], disp[3:0]};
    assign uo_out[7]   = beat;

    wire rts_n = busy;                   // high: please pause, a patch is being computed
    assign uio_out = {digit, rts_n, 1'b0, txd, 1'b0};
    assign uio_oe  = 8'b1111_1010;

    wire _unused = &{ena, ui_in[7:4], uio_in[7:3], uio_in[1], 1'b0};
endmodule
