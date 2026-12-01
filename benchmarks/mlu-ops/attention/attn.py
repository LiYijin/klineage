"""Fused multi-head attention (flash style) for MLU370. Build, check against torch, time."""
import sys
import time
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from torch_mlu.utils.cpp_extension import load

SRC = r'''
#include <torch/extension.h>
#include "framework/core/MLUStream.h"
#include "framework/core/mlu_guard.h"
#include <bang.h>
#include <math.h>

using namespace torch_mlu;

#define D 64
#define RB 16
#define KB 64

// o[bh, S, D] = softmax(q k^T / sqrt(D)) v, one task per (head, RB query rows).
// K is [S, D] row-major == column-major [D, S], which is the layout __bang_matmul wants for
// src1, so QK^T needs no transpose. V is transposed on chip for PV.
__mlu_entry__ void attn_kernel(const half* q, const half* k, const half* v, float* o,
                               int BH, int S, float scale) {
  __nram__ half qb[RB * D];
  __nram__ half vb[KB * D];
  __nram__ half vt[KB * D];
  __nram__ half ph[RB * KB];
  __nram__ float s[RB * KB];
  __nram__ float p[RB * KB];
  __nram__ float acc[RB * D];
  __nram__ float od[RB * D];
  __nram__ float stat[RB * KB];
  __nram__ float mrow[RB * KB];
  __nram__ float lrow[RB * KB];
  float alpha_[RB];
  __nram__ half kn[KB * D];   // K block, [KB][D] row-major == column-major [D][KB]
  __nram__ half wr[KB * D];   // reshaped into the WRAM layout (64-channel groups)
  __wram__ half wk[D * KB];
  __wram__ half wv[KB * D];

  int qblocks = S / RB;
  int items = BH * qblocks;
  for (int it = taskId; it < items; it += taskDim) {
    int bh = it / qblocks;
    int r0 = (it % qblocks) * RB;
    const half* qp = q + (size_t)bh * S * D + (size_t)r0 * D;
    const half* kp = k + (size_t)bh * S * D;
    const half* vp = v + (size_t)bh * S * D;
    float* op = o + (size_t)bh * S * D + (size_t)r0 * D;

    for (int i = 0; i < RB; ++i)
      __memcpy(qb + i * D, qp + i * D, D * sizeof(half), GDRAM2NRAM);
    __bang_write_zero(acc, RB * D);
    for (int r = 0; r < RB; ++r) {
      mrow[r * KB] = -1e30f;
      lrow[r * KB] = 0.f;
    }
    __sync_io();
    __sync_compute();

    for (int kb = 0; kb < S; kb += KB) {
      for (int j = 0; j < KB; ++j)
        __memcpy(kn + j * D, kp + (size_t)(kb + j) * D, D * sizeof(half), GDRAM2NRAM);
      for (int j = 0; j < KB; ++j)
        __memcpy(vb + j * D, vp + (size_t)(kb + j) * D, D * sizeof(half), GDRAM2NRAM);
      __sync_io();
      __bang_transpose(vt, vb, KB, D);   // V^T as [D][KB] row-major == column-major [KB][D]
      __sync_compute();
      // WRAM stores filters with the n dimension in 64-channel groups: reshape before the copy.
      __bang_reshape_filter(wr, kn, KB, 1, 1, D);
      __sync_compute();
      __memcpy(wk, wr, KB * D * sizeof(half), NRAM2WRAM);
      __bang_reshape_filter(wr, vt, D, 1, 1, KB);
      __sync_compute();
      __memcpy(wv, wr, KB * D * sizeof(half), NRAM2WRAM);
      __sync_move();

      __bang_matmul(s, qb, wk, RB, D, KB);
      __sync_compute();
      __bang_mul_scalar(s, s, scale, RB * KB);
      __sync_compute();

      // Per-row softmax statistics, issued for all rows before each sync so the
      // vector engine stays busy (one sync per stage instead of per row).
      for (int r = 0; r < RB; ++r)
        __bang_max(stat + r * KB, s + r * KB, KB);
      __sync_compute();
      for (int r = 0; r < RB; ++r) {
        float m_new = fmaxf(mrow[r * KB], stat[r * KB]);
        alpha_[r] = expf(mrow[r * KB] - m_new);
        mrow[r * KB] = m_new;
        __bang_add_scalar(p + r * KB, s + r * KB, -m_new, KB);
      }
      __sync_compute();
      for (int r = 0; r < RB; ++r)
        __bang_active_exp(p + r * KB, p + r * KB, KB);
      __sync_compute();
      for (int r = 0; r < RB; ++r)
        __bang_reduce_sum(stat + r * KB, p + r * KB, KB);
      __sync_compute();
      for (int r = 0; r < RB; ++r) {
        float ps = 0.f;
        for (int t = 0; t < KB; t += 32) ps += stat[r * KB + t];
        lrow[r * KB] = lrow[r * KB] * alpha_[r] + ps;
        __bang_mul_scalar(acc + r * D, acc + r * D, alpha_[r], D);
      }
      __sync_compute();
      __bang_float2half_rn(ph, p, RB * KB);
      __sync_compute();
      __bang_matmul(od, ph, wv, RB, KB, D);
      __sync_compute();
      __bang_add(acc, acc, od, RB * D);
      __sync_compute();
      __sync_io();
    }

    for (int r = 0; r < RB; ++r) {
      __bang_mul_scalar(od + r * D, acc + r * D, 1.f / lrow[r * KB], D);
      __memcpy(op + (size_t)r * D, od + r * D, D * sizeof(float), NRAM2GDRAM);
    }
    __sync_io();
  }
}

void kernel(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor output) {
  const torch_mlu::mlu::MLUGuard guard(q.device());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(q.get_device());
  cnrtDim3_t dim = {16, 1, 1};
  const int B = q.size(0), H = q.size(1), S = q.size(2), Dq = q.size(3);
  TORCH_CHECK(Dq == D && S % RB == 0 && S % KB == 0, "unsupported shape");
  const float scale = 1.f / sqrtf((float)Dq);
  attn_kernel<<<dim, CNRT_FUNC_TYPE_BLOCK, queue>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()), reinterpret_cast<const half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(v.data_ptr<at::Half>()), output.data_ptr<float>(), B * H, S, scale);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("kernel", &kernel); }
'''


def reference(q, k, v):
    q, k, v = q.float(), k.float(), v.float()
    s = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    return torch.softmax(s, dim=-1) @ v


def timeit(fn, repeat=50):
    for _ in range(10):
        fn()
    torch.mlu.synchronize()
    start, end = torch.mlu.Event(enable_timing=True), torch.mlu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeat


def main():
    Path("/mlu-env/opbench/attn.mlu").write_text(SRC)
    mod = load(name="attn_fused", sources=["/mlu-env/opbench/attn.mlu"], extra_cflags=["-O3"],
               extra_bang_cflags=["-O3", "--bang-mlu-arch=mtp_372"], with_bang=True, verbose=True)
    torch.manual_seed(0)
    for B, H, S in ((1, 8, 512), (1, 8, 1024), (2, 16, 1024)):
        q = (torch.randn(B, H, S, 64) * 0.7).half().to("mlu")
        k = (torch.randn(B, H, S, 64) * 0.7).half().to("mlu")
        v = torch.randn(B, H, S, 64).half().to("mlu")
        out = torch.empty(B, H, S, 64, dtype=torch.float32, device="mlu")
        mod.kernel(q, k, v, out)
        torch.mlu.synchronize()
        exp = reference(q, k, v)
        diff = (out - exp).abs()
        sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v).float()
        d_sdpa = (out - sdpa).abs()
        print(f"B{B} H{H} S{S}: max_abs vs fp32 ref {diff.max().item():.3e}  mean {diff.mean().item():.3e}  "
              f"allclose(1e-2) {torch.allclose(out, exp, rtol=1e-2, atol=1e-2)}  | vs torch SDPA(fp16) {d_sdpa.abs().max().item():.3e}", flush=True)
        print(f"   fused BANG {timeit(lambda: mod.kernel(q, k, v, out)):.3f} ms | torch SDPA fp16 {timeit(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)):.3f} ms | "
              f"torch unfused fp32 {timeit(lambda: reference(q, k, v)):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
