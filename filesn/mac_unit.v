// mac_unit.v
// -----------------------------------------------------------------------
// Single shared Multiply-Accumulate (MAC) unit, reused for BOTH layers.
//
// Computes: accumulator <= accumulator + (a * b)   on each cycle 'en' is high
// Accumulator clears to 0 when 'clear' is asserted (start of a new neuron).
//
// Inputs:
//   a        - signed 8-bit weight  (from weight_rom)
//   b        - signed 16-bit activation:
//                layer 1: pixel byte (0-255) zero-extended to 16 bits
//                layer 2: hidden-layer value AFTER relu_requant (0-32767)
//   en       - 1 = perform one MAC step this cycle
//   clear    - 1 = reset accumulator to 0 (use for one cycle before starting
//              a new neuron's dot product)
//
// Output:
//   acc_out  - current accumulator value (32-bit signed)
//
// Sizing rationale:
//   Layer 1 (784 terms, b in 0..255):     784 * 127 * 255   ~=  25.4M  (~25 bits)
//   Layer 2 (16 terms,  b in 0..32767):    16 * 127 * 32767  ~=  66.6M  (~27 bits)
//   Both fit comfortably in 32 bits with headroom for the bias add after.
//
// One shared MAC design (8x16 multiply) serves both layers -- no need for
// two separate multiplier widths, at the cost of a slightly wider multiply
// than layer 1 strictly needs. This maps onto a single Artix-7 DSP48E1
// slice either way (its native multiplier is up to 25x18).
// -----------------------------------------------------------------------

module mac_unit (
    input  wire        clk,
    input  wire        rst,        // synchronous, active-high
    input  wire        en,
    input  wire        clear,
    input  wire signed [7:0]  a,   // weight
    input  wire signed [15:0] b,   // activation (pixel or hidden value)
    output reg  signed [31:0] acc_out
);

    always @(posedge clk) begin
        if (rst) begin
            acc_out <= 32'sd0;
        end else if (clear) begin
            acc_out <= 32'sd0;
        end else if (en) begin
            acc_out <= acc_out + (a * b);
        end
        // else: hold current value
    end

endmodule

