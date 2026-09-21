// uart_rx.v
// -----------------------------------------------------------------------
// Simple UART receiver, 8 data bits, no parity, 1 stop bit (8N1).
// Baud rate fixed at 9600 for a reliable first hardware bring-up --
// slow enough that bit-timing issues won't mask a real design bug.
//
// clk is assumed to be the Basys3's onboard 100MHz oscillator.
//   clks_per_bit = 100,000,000 / 9600 ~= 10417
//
// Protocol: idle line is HIGH. A byte starts with a LOW start bit,
// followed by 8 data bits (LSB first), then a HIGH stop bit.
//
// Output:
//   rx_data       - the received byte, valid the same cycle rx_valid pulses
//   rx_valid      - pulses HIGH for exactly 1 cycle when a new byte has
//                   been fully received
// -----------------------------------------------------------------------

module uart_rx (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx_serial,     // the actual serial line (RsRx pin)
    output reg  [7:0] rx_data,
    output reg        rx_valid
);

    localparam CLKS_PER_BIT = 10417;

    localparam S_IDLE       = 3'd0,
               S_START_BIT  = 3'd1,
               S_DATA_BITS  = 3'd2,
               S_STOP_BIT   = 3'd3,
               S_CLEANUP    = 3'd4;

    reg [2:0]  state;
    reg [13:0] clk_count;   // counts up to CLKS_PER_BIT (~10417, needs 14 bits)
    reg [2:0]  bit_index;   // which of the 8 data bits we're on
    reg [7:0]  rx_shift;

    // Two-stage synchronizer to avoid metastability on the async serial input
    reg rx_sync_0, rx_sync_1;
    always @(posedge clk) begin
        rx_sync_0 <= rx_serial;
        rx_sync_1 <= rx_sync_0;
    end
    wire rx_line = rx_sync_1;

    always @(posedge clk) begin
        if (rst) begin
            state     <= S_IDLE;
            rx_valid  <= 1'b0;
            clk_count <= 0;
            bit_index <= 0;
        end else begin
            rx_valid <= 1'b0; // default; only pulses in S_CLEANUP below

            case (state)

                S_IDLE: begin
                    clk_count <= 0;
                    bit_index <= 0;
                    if (rx_line == 1'b0) begin   // falling edge = start bit
                        state <= S_START_BIT;
                    end
                end

                S_START_BIT: begin
                    // sample at the middle of the start bit to confirm it's real
                    if (clk_count == (CLKS_PER_BIT - 1) / 2) begin
                        if (rx_line == 1'b0) begin
                            clk_count <= 0;
                            state     <= S_DATA_BITS;
                        end else begin
                            state <= S_IDLE;   // false start (glitch), abort
                        end
                    end else begin
                        clk_count <= clk_count + 1'b1;
                    end
                end

                S_DATA_BITS: begin
                    if (clk_count < CLKS_PER_BIT - 1) begin
                        clk_count <= clk_count + 1'b1;
                    end else begin
                        clk_count <= 0;
                        rx_shift[bit_index] <= rx_line;   // sample mid-bit
                        if (bit_index < 7) begin
                            bit_index <= bit_index + 1'b1;
                        end else begin
                            bit_index <= 0;
                            state     <= S_STOP_BIT;
                        end
                    end
                end

                S_STOP_BIT: begin
                    if (clk_count < CLKS_PER_BIT - 1) begin
                        clk_count <= clk_count + 1'b1;
                    end else begin
                        rx_data   <= rx_shift;
                        rx_valid  <= 1'b1;
                        clk_count <= 0;
                        state     <= S_CLEANUP;
                    end
                end

                S_CLEANUP: begin
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
