// weight_rom.v
// -----------------------------------------------------------------------
// Holds the quantized MLP parameters (w1, b1, w2, b2) in block RAM,
// initialized at synthesis time from the .mem hex files produced by
// train_and_quantize.py.
//
// Layout (matches export() in the Python script - row-major, one
// neuron's full weight row at a time):
//   w1: 784 x 16   -> flattened index = neuron*784 + input_idx   (12544 entries, int8)
//   b1: 16                                                       (16 entries, int32)
//   w2: 16 x 10    -> flattened index = neuron*16  + input_idx   (160 entries, int8)
//   b2: 10                                                       (10 entries, int32)
//
// Biases are stored as int32 because they're pre-scaled to match their
// layer's accumulator (see quantize_bias_to_scale() in train_and_quantize.py),
// which needs significant headroom -- the layer 2 scale product in
// particular can be small enough to blow up the bias integer considerably.
//
// All memories are synchronous-read (registered output) so Vivado infers
// them as block RAM rather than distributed LUT RAM.
//
// IMPORTANT: place w1.mem, b1.mem, w2.mem, b2.mem in the same directory
// as this file (or update the paths below) before running synthesis.
// -----------------------------------------------------------------------

module weight_rom (
    input  wire        clk,

    input  wire [13:0] w1_addr,   // 0 .. 12543
    output reg  signed [7:0] w1_data,

    input  wire [3:0]  b1_addr,   // 0 .. 15
    output reg  signed [31:0] b1_data,

    input  wire [7:0]  w2_addr,   // 0 .. 159
    output reg  signed [7:0] w2_data,

    input  wire [3:0]  b2_addr,   // 0 .. 9
    output reg  signed [31:0] b2_data
);

    (* rom_style = "block" *) reg signed [7:0]  w1_mem [0:12543];
    (* rom_style = "block" *) reg signed [31:0] b1_mem [0:15];
    (* rom_style = "block" *) reg signed [7:0]  w2_mem [0:159];
    (* rom_style = "block" *) reg signed [31:0] b2_mem [0:9];

    initial begin
        $readmemh("w1.mem", w1_mem);
        $readmemh("b1.mem", b1_mem);
        $readmemh("w2.mem", w2_mem);
        $readmemh("b2.mem", b2_mem);
    end

    always @(posedge clk) begin
        w1_data <= w1_mem[w1_addr];
        b1_data <= b1_mem[b1_addr];
        w2_data <= w2_mem[w2_addr];
        b2_data <= b2_mem[b2_addr];
    end

endmodule
