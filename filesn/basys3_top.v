// basys3_top.v
// -----------------------------------------------------------------------
// Top-level integration for the Basys3.
//
// Flow: UART bytes arrive -> image_mem fills up -> once 784 bytes are in,
// automatically pulse mlp_controller's start -> wait for done -> predicted
// digit is available on mlp_controller's digit_out (which holds its value
// until the next inference completes, so it's safe to display directly).
//
// While an inference is running, incoming UART bytes are ignored (gated
// by 'busy') so a new image can't corrupt the one currently being read.
// -----------------------------------------------------------------------

module basys3_top (
    input  wire        clk,        // 100MHz onboard oscillator
    input  wire        btnC,       // center button = reset (active high)
    input  wire        RsRx,       // UART RX pin (PC TX -> FPGA RX)

    output wire [6:0]  seg,        // 7-segment cathodes (fill in via your decoder)
    output wire        dp,
    output wire [3:0]  an,         // 7-segment anodes (which digit is active)

    output wire [1:0]  led         // led[0] = busy, led[1] = done pulse (debug)
);

    wire rst = btnC;

    // ---- UART receiver ----
    wire [7:0] rx_data;
    wire       rx_valid;

    uart_rx u_uart_rx (
        .clk       (clk),
        .rst       (rst),
        .rx_serial (RsRx),
        .rx_data   (rx_data),
        .rx_valid  (rx_valid)
    );

    // ---- Image memory ----
    wire [9:0] image_addr;
    wire [7:0] image_data;
    wire       img_ready;
    reg        busy;

    image_mem u_image_mem (
        .clk      (clk),
        .rst      (rst),
        .wr_en    (rx_valid && !busy),  // ignore new bytes mid-inference
        .wr_data  (rx_data),
        .rd_addr  (image_addr),
        .rd_data  (image_data),
        .img_ready(img_ready)
    );

    // ---- MLP controller ----
    wire done;
    wire [3:0] digit_out;
    reg        start_pulse;

    mlp_controller u_mlp (
        .clk        (clk),
        .rst        (rst),
        .start      (start_pulse),
        .image_addr (image_addr),
        .image_data (image_data),
        .done       (done),
        .digit_out  (digit_out)
    );

    // ---- Busy/start control ----
    always @(posedge clk) begin
        if (rst) begin
            busy        <= 1'b0;
            start_pulse <= 1'b0;
        end else begin
            start_pulse <= 1'b0; // default; pulses below

            if (img_ready && !busy) begin
                start_pulse <= 1'b1;
                busy        <= 1'b1;
            end else if (done) begin
                busy <= 1'b0;
            end
        end
    end

    assign led = {done, busy};

    // ---- 7-segment display: show digit_out on the rightmost digit ----
    hex_to_7seg u_display (
        .hex_in (digit_out),
        .seg    (seg),
        .dp     (dp)
    );

    // Basys3 anodes are active-low; 4'b1110 enables only AN0 (rightmost digit)
    assign an = 4'b1110;

endmodule
