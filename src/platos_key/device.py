"""Select the compute device and precision for MPS, CUDA, or CPU."""

from __future__ import annotations

import gc
import torch


def get_device(preferred: str = "auto") -> torch.device:
    """Select the fastest available accelerator device."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_model_dtype(device: torch.device) -> torch.dtype:
    """Return a stable inference dtype for `device`.

    Apple Silicon uses bfloat16 in PyTorch >= 2.4.
    CUDA uses bfloat16 on Ampere+ (SM >= 8.0) and float16 on T4 (SM 7.5).
    """
    if device.type == "mps":
        return torch.bfloat16
    if device.type == "cuda":
        # Use bfloat16 on SM >= 8.0; use float16 Tensor Cores on T4 (SM 7.5).
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def clear_memory(device: torch.device | None = None) -> None:
    """Run garbage collection and free unused accelerator memory."""
    gc.collect()
    if device is None or device.type == "mps":
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    if device is None or device.type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
