"""Triton FlashAttention-2 kernel benchmark for Qwen3-4B attention dimensions.

Kernel developed via autoresearch optimization loop targeting RTX 5070 (SM-120).
Optimizations: exp2, transposed K loading, split causal loop, pre-scaled Q, autotuning.

Best result: ~59 TFLOPS at large batch/seq, 1.04-1.06x over PyTorch SDPA.

NOTE on timing methodology: The autoresearch loop used triton.testing.do_bench
(CUDA event timing, adaptive reps, L2 cache clearing). This module uses the
qbench run_kernel_benchmark infrastructure (CPU wall-clock with cuda.synchronize,
fixed 100 iterations) for consistency with Tier 3 cuBLAS results. A future
improvement would be to switch all Tier 3 benchmarks to CUDA event timing —
see triton.testing.do_bench for reference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import (
    KernelResult,
    RTX_5070_PEAKS,
    latency_stats_us,
    run_kernel_benchmark,
)


# ---------------------------------------------------------------------------
# Qwen3-4B attention constants
# ---------------------------------------------------------------------------
HEAD_DIM = 128
NUM_HEADS = 32
NUM_KV_HEADS = 8  # GQA 4:1 (kernel uses MHA; GQA is a stretch goal)

# Benchmark configs: (batch, num_heads, seq_len, head_dim, causal, label)
ATTENTION_CONFIGS = [
    # --- batch=1 (single-request prefill) ---
    (1,  32, 512,  128, True, "b1_s512"),
    (1,  32, 1024, 128, True, "b1_s1024"),
    (1,  32, 2048, 128, True, "b1_s2048"),
    (1,  32, 4096, 128, True, "b1_s4096"),
    # --- batch=4 ---
    (4,  32, 512,  128, True, "b4_s512"),
    (4,  32, 1024, 128, True, "b4_s1024"),
    (4,  32, 2048, 128, True, "b4_s2048"),
    # --- batch=8 (Tier 1 FP16 max) ---
    (8,  32, 512,  128, True, "b8_s512"),
    (8,  32, 1024, 128, True, "b8_s1024"),
    (8,  32, 2048, 128, True, "b8_s2048"),
    # --- batch=16 ---
    (16, 32, 512,  128, True, "b16_s512"),
    (16, 32, 1024, 128, True, "b16_s1024"),
    (16, 32, 2048, 128, True, "b16_s2048"),
    # --- batch=32 (Tier 2 FP8 max) ---
    (32, 32, 512,  128, True, "b32_s512"),
    (32, 32, 1024, 128, True, "b32_s1024"),
    (32, 32, 2048, 128, True, "b32_s2048"),
]


# ---------------------------------------------------------------------------
# FLOP counting
# ---------------------------------------------------------------------------
def attention_flops(batch: int, heads: int, seq_len: int, head_dim: int, causal: bool) -> int:
    """Count FLOPs for multi-head attention forward (QK^T + softmax + attn@V)."""
    flops = 4 * batch * heads * seq_len * seq_len * head_dim
    if causal:
        flops //= 2
    return flops


def attention_bytes(batch: int, heads: int, seq_len: int, head_dim: int) -> int:
    """Bytes read/written: Q + K + V (read) + Out (write), all FP16."""
    # 3 inputs + 1 output, each (batch, heads, seq_len, head_dim) FP16
    return 4 * batch * heads * seq_len * head_dim * 2


# ---------------------------------------------------------------------------
# Kernel (copy from autoresearch best)
# ---------------------------------------------------------------------------
LOG2E = tl.constexpr(1.4426950408889634)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=2, num_stages=3),
    ],
    key=["seq_len", "CAUSAL"],
)
@triton.jit
def _flash_attn_fwd(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    seq_len,
    scale,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = Q + pid_bh * stride_qh
    kt_base = K + pid_bh * stride_kh
    v_base = V + pid_bh * stride_vh
    o_base = Out + pid_bh * stride_oh

    # Load Q block and pre-scale with log2(e) for exp2
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    mask_m = offs_m < seq_len
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    q = (q * (scale * LOG2E)).to(tl.float16)

    # Online softmax state
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    if CAUSAL:
        kv_len = min((pid_m + 1) * BLOCK_M, seq_len)
    else:
        kv_len = seq_len

    if CAUSAL:
        causal_boundary = pid_m * BLOCK_M
    else:
        causal_boundary = kv_len

    offs_n = tl.arange(0, BLOCK_N)

    # --- Non-causal blocks (no masking needed) ---
    for start_n in range(0, causal_boundary, BLOCK_N):
        curr_n = start_n + offs_n

        kt_ptrs = kt_base + offs_d[:, None] * stride_kd + curr_n[None, :] * stride_kn
        kt = tl.load(kt_ptrs)

        qk = tl.dot(q, kt)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + curr_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs)

        acc += tl.dot(p.to(tl.float16), v)
        m_i = m_new

    # --- Causal boundary blocks (need masking) ---
    for start_n in range(causal_boundary, kv_len, BLOCK_N):
        curr_n = start_n + offs_n
        mask_n = curr_n < seq_len

        kt_ptrs = kt_base + offs_d[:, None] * stride_kd + curr_n[None, :] * stride_kn
        kt = tl.load(kt_ptrs, mask=mask_n[None, :], other=0.0)

        qk = tl.dot(q, kt)

        if CAUSAL:
            causal_mask = offs_m[:, None] >= curr_n[None, :]
            qk = tl.where(causal_mask, qk, float("-inf"))

        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + curr_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        acc += tl.dot(p.to(tl.float16), v)
        m_i = m_new

    # Final normalization
    acc = acc / l_i[:, None]

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(tl.float16), mask=mask_m[:, None])


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Flash Attention forward pass.

    Args:
        q: (batch, heads, seq_len, head_dim) FP16
        k: (batch, heads, seq_len, head_dim) FP16
        v: (batch, heads, seq_len, head_dim) FP16
        causal: apply causal mask

    Returns:
        output: (batch, heads, seq_len, head_dim) FP16
    """
    B, H, S, D = q.shape
    assert D == 128, f"head_dim must be 128, got {D}"
    assert q.dtype == torch.float16

    out = torch.empty_like(q)
    BLOCK_D = 128

    grid = lambda META: (triton.cdiv(S, META["BLOCK_M"]), B * H)
    scale = 1.0 / (D ** 0.5)

    _flash_attn_fwd[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        S,
        scale,
        CAUSAL=causal,
        BLOCK_D=BLOCK_D,
    )

    return out


# ---------------------------------------------------------------------------
# SDPA baseline
# ---------------------------------------------------------------------------
def measure_sdpa(
    batch: int, heads: int, seq_len: int, head_dim: int, causal: bool,
    num_warmup: int = 20, num_iterations: int = 100,
) -> list[float]:
    """Measure SDPA latencies using run_kernel_benchmark infrastructure."""
    q = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    def fn():
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)

    latencies_s, _ = run_kernel_benchmark(fn, num_warmup=num_warmup, num_iterations=num_iterations)
    return latencies_s


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def verify_kernel(atol: float = 1e-2) -> tuple[bool, float]:
    """Verify kernel output against SDPA reference. Returns (pass, max_error)."""
    torch.manual_seed(42)
    B, H, S, D = 1, 32, 512, 128
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = flash_attention(q, k, v, causal=True)

    max_err = (out - ref).abs().max().item()
    return max_err < atol, max_err


# ---------------------------------------------------------------------------
# Single-config benchmark
# ---------------------------------------------------------------------------
def run_single(
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
    label: str = "",
    num_warmup: int = 20,
    num_iterations: int = 100,
) -> KernelResult:
    """Run a single attention config benchmark. Returns KernelResult."""
    base = dict(
        backend="triton-flash-attn",
        kernel="triton_fa2_v1",
        precision="fp16",
        layer_name=label,
        m=batch,
        k=seq_len,
        n=num_heads,
        num_iterations=num_iterations,
        num_warmup=num_warmup,
    )

    try:
        torch.cuda.reset_peak_memory_stats()

        q = torch.randn(batch, num_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        def kernel_fn():
            flash_attention(q, k, v, causal=causal)

        latencies_s, gpu_stats = run_kernel_benchmark(
            kernel_fn, num_warmup=num_warmup, num_iterations=num_iterations,
        )

        lat = latency_stats_us(latencies_s)
        median_s = lat["p50"] / 1e6
        flops = attention_flops(batch, num_heads, seq_len, head_dim, causal)
        total_bytes = attention_bytes(batch, num_heads, seq_len, head_dim)
        tflops = flops / (median_s * 1e12) if median_s > 0 else 0.0
        bandwidth_gbs = total_bytes / (median_s * 1e9) if median_s > 0 else 0.0
        pct_peak = (tflops / RTX_5070_PEAKS["fp16_tflops"]) * 100.0
        arith_intensity = flops / total_bytes if total_bytes > 0 else 0.0

        vram_peak_torch = torch.cuda.max_memory_allocated() / (1024**2)
        vram_peak = max(vram_peak_torch, gpu_stats["vram_peak_mb"])

        return KernelResult(
            **base,
            tflops=tflops,
            pct_peak=pct_peak,
            bandwidth_gbs=bandwidth_gbs,
            arithmetic_intensity=arith_intensity,
            latency_us_mean=lat["mean"],
            latency_us_p50=lat["p50"],
            latency_us_p95=lat["p95"],
            gpu_util_pct=gpu_stats["gpu_util_pct"],
            power_avg_watts=gpu_stats["power_avg_watts"],
            vram_peak_mb=vram_peak,
            gpu_name=gpu_stats["gpu_name"],
            driver_version=gpu_stats["driver_version"],
            status="success",
        )

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return KernelResult(**base, status="oom", error_msg=f"OOM at b={batch} s={seq_len}")
    except Exception as e:
        torch.cuda.empty_cache()
        return KernelResult(**base, status="error", error_msg=str(e))
