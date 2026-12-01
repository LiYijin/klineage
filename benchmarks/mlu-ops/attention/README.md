# Fused attention on MLU370

Single-kernel multi-head attention with online softmax: QK^T and PV on
\\_\_bang_matmul\ (half inputs, float accumulate), fp32 output.
Verified on MLU370 against an fp32 reference (max abs error 1.1e-4) for
(B, H, S) = (1, 8, 512), (1, 8, 1024), (2, 16, 1024) with D = 64.

| B, H, S | BANG ms | torch SDPA fp16 | torch unfused fp32 |
|---|---|---|---|
| 1, 8, 512 | 2.10 | 0.53 | 0.33 |
| 1, 8, 1024 | 8.24 | 1.71 | 1.07 |
| 2, 16, 1024 | 33.0 | 6.15 | 3.83 |

\__bang_matmul\ needs src1 reshaped with \\_\_bang_reshape_filter\ before the
WRAM copy; a row-major [N, K] weight is already the column-major [K, N] it
expects, and V is transposed on chip with \\_\_bang_transpose\.

\ttn.py\ builds the kernel through torch_mlu's JIT loader, checks it and
times it; the kernel source is the \SRC\ string.
