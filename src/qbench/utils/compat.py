"""SM-120 (Blackwell) compatibility checks."""

from __future__ import annotations

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def get_gpu_info() -> dict:
    """Return basic GPU information.

    Uses torch when available, falls back to pynvml.
    """
    if _HAS_TORCH and torch.cuda.is_available():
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
    # Fallback: use pynvml
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        pynvml.nvmlShutdown()
        return {
            "available": True,
            "name": name,
            "total_memory_mb": mem.total / (1024**2),
            "driver_version": driver,
        }
    except Exception:
        return {"available": False}


def check_sm120() -> bool:
    """Return True if the current GPU is SM-120 (Blackwell)."""
    if not _HAS_TORCH or not torch.cuda.is_available():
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
    if "compute_capability" in info:
        print(f"Compute:  {info['compute_capability']} ({info['sm']})")
    print(f"VRAM:     {info['total_memory_mb']:.0f} MB")
    if "cuda_version" in info:
        print(f"CUDA:     {info['cuda_version']}")
    if "torch_version" in info:
        print(f"PyTorch:  {info['torch_version']}")
    if "driver_version" in info:
        print(f"Driver:   {info['driver_version']}")
    if _HAS_TORCH:
        print(f"FA2:      {'yes' if check_flash_attention() else 'no'}")
    if check_sm120():
        print("Note:     SM-120 (Blackwell) detected — FA3 not supported, use SDPA or FA2 community wheels")
