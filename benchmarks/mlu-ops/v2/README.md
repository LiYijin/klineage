# v2 templates (manual-guided, not yet verified on hardware)

Built after reading the BANG C 4.7.2 reference and programming guide 1.7.0:

- elementwise: three-stage ping-pong pipeline (`__sync_io_move_compute`),
  NRAM budget 512 KB instead of 64 KB chunks
- GEMM: `__bang_matmul` with column-major src1; a row-major [N, K] weight is
  already that layout, so `x @ w.t()` needs no transpose. Adds fp16 -> fp32
  variants and a 1024^3 shape
- reductions: 16 rows per GDRAM round trip

`opbench.py` here is standalone (same CLI as the v1 file one level up);
deploy it to its own directory so results and records do not mix with v1.
