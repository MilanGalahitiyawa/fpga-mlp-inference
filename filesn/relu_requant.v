// relu_requant.v
// -----------------------------------------------------------------------
// Applies ReLU (clip negative to 0) and saturates the result down to a
// 16-bit range, so a wide 33-bit (accumulator + bias) value can become
// the next layer's MAC input without needing a wide multiplier throughout
// the whole design.
//
// This is a combinational block -- register its output externally if
// you need it to land in the same cycle as other pipeline stages.
//
// Input:
//   acc_plus_bias - signed 33-bit value (32-bit accumulator + 32-bit bias,
//                   one extra bit of headroom for the add)
// Output:
//   act_out       - signed 16-bit, always in range 0 .. 32767
// -----------------------------------------------------------------------

module relu_requant (
    input  wire signed [32:0] acc_plus_bias,
    output reg  signed [15:0] act_out
);

    localparam signed [32:0] SAT_MAX = 33'sd32767;

    always @(*) begin
        if (acc_plus_bias <= 0) begin
            act_out = 16'sd0;                  // ReLU: negative -> 0
        end else if (acc_plus_bias > SAT_MAX) begin
            act_out = 16'sd32767;              // saturate to max positive int16
        end else begin
            act_out = acc_plus_bias[15:0];
        end
    end

endmodule
