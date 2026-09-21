// image_mem.v
// -----------------------------------------------------------------------
// Stores one 784-byte MNIST image, written one byte at a time by uart_rx,
// read combinationally by mlp_controller.
//
// IMPORTANT: read must be combinational (no clock latency) -- this is the
// timing assumption mlp_controller was built against (see its header
// comment). Using distributed RAM (LUTRAM) here, not block RAM, since
// 784 bytes is small and doesn't need BRAM's synchronous-only read.
//
// Write side: every time uart_rx asserts rx_valid, the received byte is
// written at the current write address, which then auto-increments.
// After 784 bytes, write_addr wraps and img_ready pulses for 1 cycle --
// the top level uses this to know when to kick off inference.
// -----------------------------------------------------------------------

module image_mem (
    input  wire       clk,
    input  wire       rst,

    // Write side (from uart_rx)
    input  wire        wr_en,      // = uart_rx's rx_valid
    input  wire [7:0]  wr_data,    // = uart_rx's rx_data

    // Read side (from mlp_controller) -- combinational
    input  wire [9:0]  rd_addr,
    output wire [7:0]  rd_data,

    output reg         img_ready   // pulses 1 cycle once 784 bytes received
);

    (* ram_style = "distributed" *) reg [7:0] mem [0:783];
    reg [9:0] wr_addr;

    assign rd_data = mem[rd_addr];

    always @(posedge clk) begin
        if (rst) begin
            wr_addr   <= 10'd0;
            img_ready <= 1'b0;
        end else begin
            img_ready <= 1'b0; // default; only pulses below

            if (wr_en) begin
                mem[wr_addr] <= wr_data;
                if (wr_addr == 10'd783) begin
                    wr_addr   <= 10'd0;
                    img_ready <= 1'b1;
                end else begin
                    wr_addr <= wr_addr + 10'd1;
                end
            end
        end
    end

endmodule
