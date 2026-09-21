`timescale 1ns / 1ps
// -----------------------------------------------------------------------
// tb_mlp_controller.v
// -----------------------------------------------------------------------
// Loads one MNIST test image (exported by train_and_quantize.py into
// fpga_export/test_images/) into a simple behavioral image memory, runs
// one full inference through mlp_controller, and checks the predicted
// digit against the known label.
//
// SETUP BEFORE RUNNING:
//   1. Copy w1.mem, b1.mem, w2.mem, b2.mem (from fpga_export/) into the
//      simulation working directory -- in Vivado this is typically
//      <project>.sim/sim_1/behav/xsim/  (weight_rom.v's $readmemh calls
//      are resolved relative to wherever the simulator actually runs).
//   2. Copy one test image file, e.g. fpga_export/test_images/
//      test_0_label7.mem, into that same directory.
//   3. Update TEST_IMAGE_FILE and EXPECTED_LABEL below to match whichever
//      test image you copied (the label is in the filename).
//   4. IMPORTANT: add this file as a SIMULATION SOURCE in Vivado, not a
//      design source -- putting a testbench in Design Sources causes the
//      "design is empty" error you've hit before.
//
// Expected runtime: ~25,600 clock cycles (~256us at 100MHz). The timeout
// below gives generous headroom in case the FSM gets stuck.
// -----------------------------------------------------------------------

module tb_mlp_controller;

    reg clk = 0;
    reg rst = 1;
    reg start = 0;

    // ---- Point these at whichever test image you copied in ----
    localparam TEST_IMAGE_FILE   = "test_3_label0.mem";
    localparam [3:0] EXPECTED_LABEL = 4'd0;

    // ---- Behavioral image memory (combinational read -- matches the
    //      timing assumption mlp_controller makes: image_data is valid
    //      the same cycle image_addr changes, no extra latency state) ----
    reg [7:0] image_mem [0:783];
    wire [9:0] image_addr;
    wire [7:0] image_data = image_mem[image_addr];

    initial begin
        $readmemh(TEST_IMAGE_FILE, image_mem);
    end

    // 100 MHz clock, matching the Basys3 onboard oscillator
    always #5 clk = ~clk;

    wire done;
    wire [3:0] digit_out;

    mlp_controller dut (
        .clk        (clk),
        .rst        (rst),
        .start      (start),
        .image_addr (image_addr),
        .image_data (image_data),
        .done       (done),
        .digit_out  (digit_out)
    );

    initial begin
        rst   = 1;
        start = 0;
        repeat (5) @(posedge clk);
        rst = 0;
        @(posedge clk);

        // Pulse 'start' for exactly one cycle
        start = 1;
        @(posedge clk);
        start = 0;

        // Wait for 'done', with a timeout so a stuck FSM doesn't hang the sim forever
        fork : wait_or_timeout
            begin
                wait (done == 1'b1);
                disable wait_or_timeout;
            end
            begin
                #1_000_000; // 1ms sim time; inference should finish in ~0.26ms
                $display("TIMEOUT: 'done' never asserted -- FSM is likely stuck.");
                $finish;
            end
        join

        @(posedge clk); // let digit_out settle
        $display("--------------------------------------------------");
        $display("Test image      : %s", TEST_IMAGE_FILE);
        $display("Predicted digit : %0d", digit_out);
        $display("Expected label  : %0d", EXPECTED_LABEL);
        if (digit_out == EXPECTED_LABEL)
            $display("RESULT: PASS");
        else
            $display("RESULT: FAIL");
        $display("--------------------------------------------------");

        $finish;
    end

endmodule
