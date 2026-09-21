// hex_to_7seg.v
// -----------------------------------------------------------------------
// Decodes a 4-bit value (0-9 used here, though 0-F all defined) into the
// 7-segment cathode pattern for the Basys3's common-anode display.
//
// Basys3 segments are ACTIVE LOW (0 = segment on, 1 = segment off).
// Port bit order matches Digilent's standard Basys3 master XDC mapping:
//   seg[0]=a  seg[1]=b  seg[2]=c  seg[3]=d  seg[4]=e  seg[5]=f  seg[6]=g
// -----------------------------------------------------------------------

module hex_to_7seg (
    input  wire [3:0] hex_in,
    output reg  [6:0] seg,   // {g,f,e,d,c,b,a} order internally, see case below
    output wire       dp
);

    assign dp = 1'b1;  // decimal point always off (active low)

    // seg written as 7'b_g_f_e_d_c_b_a (MSB..LSB), matching port order above
    always @(*) begin
        case (hex_in)
            4'h0: seg = 7'b1000000;
            4'h1: seg = 7'b1111001;
            4'h2: seg = 7'b0100100;
            4'h3: seg = 7'b0110000;
            4'h4: seg = 7'b0011001;
            4'h5: seg = 7'b0010010;
            4'h6: seg = 7'b0000010;
            4'h7: seg = 7'b1111000;
            4'h8: seg = 7'b0000000;
            4'h9: seg = 7'b0010000;
            default: seg = 7'b0111111; // '-' for anything out of 0-9 range
        endcase
    end

endmodule
