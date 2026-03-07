"""cuBLAS FP16 vs FP8 GEMM baseline benchmark.

FP16: torch.matmul → cuBLAS HGEMM (same codepath as nn.Linear)
FP8:  torch.ops.aten._scaled_mm_v2 → cuBLAS FP8 GEMM with row-wise scaling

Note: On SM-120 (Blackwell), the standard torch._scaled_mm is not supported.
We use _scaled_mm_v2 with recipe=1 (row-wise scaling) and column-major B layout,
which dispatches to the correct cuBLAS FP8 GEMM algorithm.
"""

from __future__ import annotations

import torch

from . import (
    KernelResult,
    compute_gemm_metrics,
    latency_stats_us,
    run_kernel_benchmark,
)


def _create_fp16_inputs(
    m: int, k: int, n: int, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create random FP16 matrices A(m, k) and B(k, n)."""
    a = torch.randn(m, k, dtype=torch.float16, device=device)
    b = torch.randn(k, n, dtype=torch.float16, device=device)
    return a, b


def _create_fp8_inputs(
    m: int, k: int, n: int, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create FP8 inputs for _scaled_mm_v2 recipe=1 (row-wise scaling).

    _scaled_mm_v2 with recipe=1 requires:
      - A: float8_e4m3fn, shape (M, K), row-major
      - B: float8_e4m3fn, shape (K, N), column-major (stride(0)==1)
      - scale_a: shape (M, 1) — per-row scale for A
      - scale_b: shape (1, N) — per-column scale for B
    """
    a_fp16 = torch.randn(m, k, dtype=torch.float16, device=device)
    b_fp16 = torch.randn(k, n, dtype=torch.float16, device=device)

    a = a_fp16.to(torch.float8_e4m3fn)
    # B must be column-major: transpose to (N,K), make contiguous, transpose back
    b = b_fp16.to(torch.float8_e4m3fn).t().contiguous().t()

    # Row-wise scales (all ones = no per-row rescaling)
    scale_a = torch.ones(m, 1, device=device)
    scale_b = torch.ones(1, n, device=device)

    return a, b, scale_a, scale_b


def verify_fp8_support(device: str = "cuda") -> bool:
    """Smoke test that FP8 GEMM works on this GPU.

    Creates small 64x64 FP8 matrices and verifies _scaled_mm_v2 produces
    a result close to the FP16 reference.
    """
    m, k, n = 64, 64, 64

    # FP16 reference
    a_fp16 = torch.randn(m, k, dtype=torch.float16, device=device)
    b_fp16 = torch.randn(k, n, dtype=torch.float16, device=device)
    ref = a_fp16 @ b_fp16

    # FP8 via _scaled_mm_v2 recipe=1
    a_fp8 = a_fp16.to(torch.float8_e4m3fn)
    b_fp8 = b_fp16.to(torch.float8_e4m3fn).t().contiguous().t()
    sa = torch.ones(m, 1, device=device)
    sb = torch.ones(1, n, device=device)

    result = torch.ops.aten._scaled_mm_v2(
        a_fp8, b_fp8, [sa], [1], [0], [sb], [1], [0], None, torch.bfloat16,
    )
    result_fp16 = result.to(torch.float16)

    abs_err = (result_fp16 - ref).abs().mean().item()
    ref_scale = ref.abs().mean().item()
    rel_err = abs_err / ref_scale if ref_scale > 0 else abs_err

    passed = rel_err < 0.2  # FP8 e4m3 has ~1/16 precision, 20% is generous
    return passed


def run_single(
    m: int,
    k: int,
    n: int,
    precision: str,
    layer_name: str = "",
    num_warmup: int = 20,
    num_iterations: int = 100,
    device: str = "cuda",
) -> KernelResult:
    """Run a single GEMM benchmark at given dimensions and precision."""
    base = dict(
        backend="cublas-gemm",
        kernel=f"cublas_{precision}",
        precision=precision,
        layer_name=layer_name,
        m=m, k=k, n=n,
        num_iterations=num_iterations,
        num_warmup=num_warmup,
    )

    try:
        torch.cuda.reset_peak_memory_stats()

        if precision == "fp16":
            a, b = _create_fp16_inputs(m, k, n, device)

            def kernel_fn():
                torch.matmul(a, b)

        elif precision == "fp8":
            a, b, sa, sb = _create_fp8_inputs(m, k, n, device)

            def kernel_fn():
                torch.ops.aten._scaled_mm_v2(
                    a, b, [sa], [1], [0], [sb], [1], [0], None, torch.bfloat16,
                )

        else:
            return KernelResult(
                **base,
                status="error",
                error_msg=f"Unsupported precision: {precision}",
            )

        latencies_s, gpu_stats = run_kernel_benchmark(
            kernel_fn, num_warmup=num_warmup, num_iterations=num_iterations,
        )

        # Compute metrics from median latency
        lat = latency_stats_us(latencies_s)
        median_s = lat["p50"] / 1e6
        metrics = compute_gemm_metrics(m, k, n, median_s, precision)

        vram_peak_torch = torch.cuda.max_memory_allocated() / (1024**2)
        vram_peak = max(vram_peak_torch, gpu_stats["vram_peak_mb"])

        return KernelResult(
            **base,
            tflops=metrics["tflops"],
            pct_peak=metrics["pct_peak"],
            bandwidth_gbs=metrics["bandwidth_gbs"],
            arithmetic_intensity=metrics["arithmetic_intensity"],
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
        return KernelResult(
            **base,
            status="oom",
            error_msg=f"CUDA OOM at M={m}, K={k}, N={n}",
        )
    except Exception as e:
        torch.cuda.empty_cache()
        return KernelResult(
            **base,
            status="error",
            error_msg=str(e),
        )
