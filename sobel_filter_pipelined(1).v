module sobel_filter_pipelined #(+
    parameter DATA_WIDTH = 8,
    parameter IMG_WIDTH  = 512
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire [DATA_WIDTH-1:0]  pixel_in,
    input  wire                   pixel_valid,
    output reg  [DATA_WIDTH+3:0]  edge_out,
    output reg                    edge_valid
);

// ============================================================
// LINE BUFFERS
// ============================================================
reg [DATA_WIDTH-1:0] line1 [0:IMG_WIDTH-1];
reg [DATA_WIDTH-1:0] line2 [0:IMG_WIDTH-1];

integer i;
initial begin
    for (i = 0; i < IMG_WIDTH; i = i + 1) begin
        line1[i] = 0;
        line2[i] = 0;
    end
end

// ============================================================
// WINDOW REGISTERS
// ============================================================
reg [DATA_WIDTH-1:0] p00,p01,p02;
reg [DATA_WIDTH-1:0] p10,p11,p12;
reg [DATA_WIDTH-1:0] p20,p21,p22;

integer col, row;

wire window_valid = (row >= 2 && col >= 2 && pixel_valid);

// ============================================================
// WINDOW GENERATION (STAGE 0)
// ============================================================
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        col <= 0;
        row <= 0;
        p00<=0; p01<=0; p02<=0;
        p10<=0; p11<=0; p12<=0;
        p20<=0; p21<=0; p22<=0;
    end else if (pixel_valid) begin

        line2[col] <= line1[col];
        line1[col] <= pixel_in;

        p00 <= p01; p01 <= p02; p02 <= line2[col];
        p10 <= p11; p11 <= p12; p12 <= line1[col];
        p20 <= p21; p21 <= p22; p22 <= pixel_in;

        if (col == IMG_WIDTH-1) begin
            col <= 0;
            row <= row + 1;
        end else begin
            col <= col + 1;
        end
    end
end

// ============================================================
// PIPELINE VALID SIGNALS
// ============================================================
reg v1, v2;

// ============================================================
// STAGE 1: Gx, Gy COMPUTATION
// ============================================================
reg signed [DATA_WIDTH+3:0] gx, gy;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        gx <= 0;
        gy <= 0;
        v1 <= 0;
    end else begin
        gx <= (p02 - p00) + ((p12 - p10) <<< 1) + (p22 - p20);
        gy <= -(p00 + (p01 <<< 1) + p02) + (p20 + (p21 <<< 1) + p22);
        v1 <= window_valid;
    end
end

// ============================================================
// STAGE 2: ABSOLUTE + ADD
// ============================================================
wire [DATA_WIDTH+3:0] abs_gx = gx[DATA_WIDTH+3] ? (~gx + 1) : gx;
wire [DATA_WIDTH+3:0] abs_gy = gy[DATA_WIDTH+3] ? (~gy + 1) : gy;

reg [DATA_WIDTH+3:0] mag;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        mag <= 0;
        v2  <= 0;
    end else begin
        mag <= abs_gx + abs_gy;
        v2  <= v1;
    end
end

// ============================================================
// STAGE 3: OUTPUT REGISTER
// ============================================================
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        edge_out   <= 0;
        edge_valid <= 0;
    end else begin
        edge_out   <= mag;
        edge_valid <= v2;
    end
end

endmodule