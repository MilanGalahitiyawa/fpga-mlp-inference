// mlp_controller.v
// -----------------------------------------------------------------------
// Sequences a full MLP inference (784 -> 16 -> 10) using ONE shared MAC
// unit, reused across every neuron in both layers.
//
// Assumes an external image_mem (built separately, fed by UART) that
// this module reads from via image_addr/image_data -- this module does
// NOT receive the image itself, only reads it once 'start' is pulsed.
//
// Timing note: weight_rom uses SYNCHRONOUS (registered) reads, so every
// ROM access takes one extra cycle to become valid. This controller uses
// a simple 2-cycle-per-MAC-step pattern to handle that cleanly:
//   cycle A (xxx_ADDR state): drive the address
//   cycle B (xxx_ACC  state): data is now valid -> pulse mac 'en'
// This costs some throughput (2 cycles/MAC instead of 1) but keeps the
// timing easy to reason about. Total inference: ~2*(784*16 + 16*10)
// cycles =~ 25,600 cycles -- at 100MHz that's ~0.26ms, plenty fast.
//
// Ports:
//   clk, rst        - synchronous reset, active-high
//   start           - pulse high for 1 cycle to begin inference
//                     (image_mem must already be fully loaded)
//   image_addr      - address driven to external image_mem (0..783)
//   image_data      - pixel byte read back from image_mem (unsigned 0-255)
//   done            - goes high for 1 cycle when digit_out is valid
//   digit_out       - predicted digit (0-9), valid when 'done' pulses
// -----------------------------------------------------------------------

module mlp_controller (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,

    output reg  [9:0]  image_addr,
    input  wire [7:0]  image_data,

    output reg         done,
    output reg  [3:0]  digit_out
);

    // -------------------------------------------------------------
    // State machine
    // -------------------------------------------------------------
    localparam S_IDLE    = 4'd0,
               S_H_ADDR   = 4'd1,
               S_H_ACC    = 4'd2,
               S_H_BIAS   = 4'd3,
               S_O_ADDR   = 4'd4,
               S_O_ACC    = 4'd5,
               S_O_BIAS   = 4'd6,
               S_ARGMAX   = 4'd7,
               S_DONE     = 4'd8;

    reg [3:0] state;

    // -------------------------------------------------------------
    // Loop counters
    // -------------------------------------------------------------
    reg [3:0] h;          // hidden neuron index 0..15
    reg [9:0] i;          // layer-1 input index  0..783
    reg [3:0] o;          // output neuron index  0..9
    reg [3:0] j;          // layer-2 input index  0..15

    // -------------------------------------------------------------
    // Storage for intermediate results
    // -------------------------------------------------------------
    reg signed [15:0] hidden_mem [0:15];   // post-ReLU hidden activations
    reg signed [31:0] output_mem [0:9];    // raw output pre-activations

    // -------------------------------------------------------------
    // Weight ROM
    // -------------------------------------------------------------
    reg  [13:0] w1_addr;
    reg  [3:0]  b1_addr;
    reg  [7:0]  w2_addr;
    reg  [3:0]  b2_addr;
    wire signed [7:0]  w1_data, w2_data;
    wire signed [31:0] b1_data, b2_data;

    weight_rom u_weight_rom (
        .clk     (clk),
        .w1_addr (w1_addr), .w1_data (w1_data),
        .b1_addr (b1_addr), .b1_data (b1_data),
        .w2_addr (w2_addr), .w2_data (w2_data),
        .b2_addr (b2_addr), .b2_data (b2_data)
    );

    // -------------------------------------------------------------
    // Shared MAC unit
    // -------------------------------------------------------------
    reg               mac_en, mac_clear;
    reg  signed [7:0]  mac_a;
    reg  signed [15:0] mac_b;
    wire signed [31:0] mac_acc;

    mac_unit u_mac (
        .clk     (clk),
        .rst     (rst),
        .en      (mac_en),
        .clear   (mac_clear),
        .a       (mac_a),
        .b       (mac_b),
        .acc_out (mac_acc)
    );

    // -------------------------------------------------------------
    // ReLU + requantize (layer 1 output -> layer 2 input width)
    // -------------------------------------------------------------
    wire signed [32:0] h_acc_plus_bias = {mac_acc[31], mac_acc} + {b1_data[31], b1_data};
    wire signed [15:0] h_activation;

    relu_requant u_relu (
        .acc_plus_bias (h_acc_plus_bias),
        .act_out       (h_activation)
    );

    // -------------------------------------------------------------
    // Argmax over output_mem -- pure combinational logic, kept in its
    // own always @(*) block so it never mixes with the sequential FSM's
    // non-blocking assignments (mixing blocking/non-blocking in one
    // always block is a common source of sim-vs-synthesis mismatches).
    // -------------------------------------------------------------
    reg signed [31:0] best_val_comb;
    reg [3:0]         best_idx_comb;
    integer k;

    always @(*) begin
        best_val_comb = output_mem[0];
        best_idx_comb = 4'd0;
        for (k = 1; k < 10; k = k + 1) begin
            if (output_mem[k] > best_val_comb) begin
                best_val_comb = output_mem[k];
                best_idx_comb = k[3:0];
            end
        end
    end

    // -------------------------------------------------------------
    // Main FSM
    // -------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            digit_out  <= 4'd0;
            h <= 0; i <= 0; o <= 0; j <= 0;
            mac_en <= 1'b0; mac_clear <= 1'b0;
        end else begin
            // defaults each cycle; overridden below where needed
            mac_en    <= 1'b0;
            mac_clear <= 1'b0;
            done      <= 1'b0;

            case (state)

                // -----------------------------------------------
                S_IDLE: begin
                    if (start) begin
                        h <= 0; i <= 0;
                        mac_clear  <= 1'b1;           // zero the accumulator
                        image_addr <= 10'd0;
                        w1_addr    <= 14'd0;
                        b1_addr    <= 4'd0;            // constant per neuron h
                        state      <= S_H_ADDR;
                    end
                end

                // ---- Layer 1: hidden neuron 'h', input index 'i' ----
                S_H_ADDR: begin
                    // address already driven (set here or at loop-back below)
                    state <= S_H_ACC;
                end

                S_H_ACC: begin
                    mac_a  <= w1_data;
                    mac_b  <= {8'b0, image_data};      // zero-extend pixel 0-255
                    mac_en <= 1'b1;
                    if (i == 10'd783) begin
                        state <= S_H_BIAS;
                    end else begin
                        i          <= i + 10'd1;
                        image_addr <= i + 10'd1;
                        w1_addr    <= h * 14'd784 + (i + 10'd1);
                        state      <= S_H_ADDR;
                    end
                end

                S_H_BIAS: begin
                    // h_activation now reflects: relu(mac_acc + b1_data)
                    hidden_mem[h] <= h_activation;
                    if (h == 4'd15) begin
                        // move on to layer 2
                        o <= 0; j <= 0;
                        mac_clear <= 1'b1;
                        w2_addr   <= 8'd0;
                        b2_addr   <= 4'd0;
                        state     <= S_O_ADDR;
                    end else begin
                        h          <= h + 4'd1;
                        i          <= 0;
                        mac_clear  <= 1'b1;
                        image_addr <= 10'd0;
                        w1_addr    <= (h + 4'd1) * 14'd784;
                        b1_addr    <= h + 4'd1;
                        state      <= S_H_ADDR;
                    end
                end

                // ---- Layer 2: output neuron 'o', input index 'j' ----
                S_O_ADDR: begin
                    state <= S_O_ACC;
                end

                S_O_ACC: begin
                    mac_a  <= w2_data;
                    mac_b  <= hidden_mem[j];           // already 16-bit signed
                    mac_en <= 1'b1;
                    if (j == 4'd15) begin
                        state <= S_O_BIAS;
                    end else begin
                        j       <= j + 4'd1;
                        w2_addr <= {o, j + 4'd1};
                        state   <= S_O_ADDR;
                    end
                end

                S_O_BIAS: begin
                    output_mem[o] <= mac_acc + b2_data; // no ReLU on final layer
                    if (o == 4'd9) begin
                        state <= S_ARGMAX;
                    end else begin
                        o         <= o + 4'd1;
                        j         <= 0;
                        mac_clear <= 1'b1;
                        w2_addr   <= {o + 4'd1, 4'd0};
                        b2_addr   <= o + 4'd1;
                        state     <= S_O_ADDR;
                    end
                end

                // ---- Argmax over the 10 output values ----
                S_ARGMAX: begin
                    // best_idx_comb is computed combinationally above from
                    // the now-final output_mem contents
                    digit_out <= best_idx_comb;
                    state     <= S_DONE;
                end

                // ---- Done: hold result, wait for next start ----
                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
