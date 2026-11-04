"""CUDA memory snapshots for training logs and episode metrics."""


def gpu_memory_snapshot(device):
    """Return CUDA memory use in MiB, or None when training on CPU."""
    import torch

    if device.type != "cuda" or not torch.cuda.is_available():
        return None

    mib = 1024 ** 2
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / mib,
        "reserved_mib": torch.cuda.memory_reserved(device) / mib,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib,
    }


def reset_gpu_memory_peak(device):
    """Start a fresh peak measurement while retaining current allocations."""
    import torch

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def format_gpu_memory(snapshot):
    if snapshot is None:
        return "GPU memory: unavailable (CPU run)"
    return (f"GPU memory: allocated={snapshot['allocated_mib']:.1f} MiB, "
            f"reserved={snapshot['reserved_mib']:.1f} MiB, "
            f"peak allocated={snapshot['peak_allocated_mib']:.1f} MiB, "
            f"peak reserved={snapshot['peak_reserved_mib']:.1f} MiB")
