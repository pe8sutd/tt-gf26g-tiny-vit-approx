/*
 * Copyright (c) 2026 pe8sutd
 * SPDX-License-Identifier: Apache-2.0
 *
 * Half-duplex 8N1 UART, baud rate = clock / 174 (57600 baud at 10 MHz,
 * 115200 baud at 20 MHz), or clock / 1042 (9600 baud at 10 MHz) when `slow` is 1.  One baud counter and one bit counter
 * are shared by the receiver and the transmitter; an incoming start bit wins.
 *
 * Every character sent starts with one idle (high) bit, so a receiver whose line
 * was low before (TX shares a pin with the display) sees a clean start bit.
 *
 * The receiver has no shift register: every data bit is handed over the moment
 * it is sampled (rx_stb, with rx_idx = 0 for the first bit on the line).
 */
`default_nettype none

module uart_rx_tx (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rxd,
    input  wire       slow,          // 0: clock / 174, 1: clock / 1042
    output wire       txd,
    output wire       tx_busy,       // a character is being sent
    output wire       rx_bit,        // value of the sampled bit
    output wire       rx_stb,        // high for one cycle per received data bit
    output wire [2:0] rx_idx,        // which data bit
    output wire       rx_busy,
    input  wire       tx_start,      // send the digit as one ASCII character
    input  wire [3:0] tx_digit
);
    reg [1:0] sync;
    reg [10:0] baud;
    wire [10:0] full = slow ? 11'd1041 : 11'd173;
    wire [10:0] half = slow ? 11'd520  : 11'd86;
    reg [3:0] cnt;                   // 15 = idle bit, 0 = start, 1..8 = data, 9 = stop
    reg       rx_on, tx_on;

    wire rx    = sync[1];
    wire tick  = (baud == 11'd0);
    wire start = !rx_on && !rx;      // falling edge while not receiving

    always @(posedge clk) begin
        if (!rst_n) begin
            sync  <= 2'b11;
            baud  <= 11'd0;
            cnt   <= 4'd0;
            rx_on <= 1'b0;
            tx_on <= 1'b0;
        end else begin
            sync <= {sync[0], rxd};
            if (start)                     baud <= half;     // centre of the start bit
            else if (tx_start || tick)     baud <= full;
            else                           baud <= baud - 11'd1;

            if (start || tx_start) begin
                rx_on <= start;
                tx_on <= !start;
                cnt   <= start ? 4'd0 : 4'd15;
            end else if (tick && (rx_on || tx_on)) begin
                cnt <= cnt + 4'd1;
                // a start bit that is high again at its centre was a glitch
                if (cnt == 4'd9 || (rx_on && cnt == 4'd0 && rx)) begin
                    rx_on <= 1'b0;
                    tx_on <= 1'b0;
                end
            end
        end
    end

    wire [3:0] idx = cnt - 4'd1;
    wire _unused = idx[3];
    assign rx_bit  = rx;
    assign rx_stb  = rx_on && tick && (cnt != 4'd0) && (cnt != 4'd9);
    assign rx_idx  = idx[2:0];
    assign rx_busy = rx_on;

    // '0' + digit = 0011dddd, LSB first, between a start (0) and a stop (1) bit
    reg tx_bit;
    always @* begin
        case (cnt)
            4'd1:    tx_bit = tx_digit[0];
            4'd2:    tx_bit = tx_digit[1];
            4'd3:    tx_bit = tx_digit[2];
            4'd4:    tx_bit = tx_digit[3];
            4'd5,
            4'd6,
            4'd9,
            4'd15:    tx_bit = 1'b1;
            default: tx_bit = 1'b0;  // start bit and data bits 6, 7
        endcase
    end
    assign txd     = !tx_on || tx_bit;
    assign tx_busy = tx_on;
endmodule
