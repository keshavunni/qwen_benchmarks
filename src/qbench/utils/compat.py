"""SM-120 (Blackwell) compatibility checks."""

from __future__ import annotations

import torch


def get_gpu_info() -> dict:
    """Return basic GPU information."""
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm": f"sm_{props.major}{props.minor}",
        "total_memory_mb": props.total_memory / (1024**2),
        "cuda_version": torch.version.cuda or "unknown",
        "torch_version": torch.__version__,
    }


def check_sm120() -> bool:
    """Return True if the current GPU is SM-120 (Blackwell)."""
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return props.major == 12 and props.minor == 0


def check_flash_attention() -> bool:
    """Return True if FlashAttention 2 is importable."""
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def print_system_info() -> None:
    """Print a diagnostic summary of the GPU environment."""
    info = get_gpu_info()
    if not info["available"]:
        print("CUDA is not available.")
        return

    print(f"GPU:      {info['name']}")
    print(f"Compute:  {info['compute_capability']} ({info['sm']})")
    print(f"VRAM:     {info['total_memory_mb']:.0f} MB")
    print(f"CUDA:     {info['cuda_version']}")
    print(f"PyTorch:  {info['torch_version']}")
    print(f"FA2:      {'yes' if check_flash_attention() else 'no'}")
    if check_sm120():
        print("Note:     SM-120 (Blackwell) detected — FA3 not supported, use SDPA or FA2 community wheels")
