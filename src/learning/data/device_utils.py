"""Device and local resource settings for input compatibility."""

from pathlib import Path

import torch
import yaml


def resolve_device(device):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Expected a CPU or CUDA device, got {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device} was requested but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {device} is outside the available device range")
    return device


def cpu_profile(root):
    path = Path(root) / "configs/learning_cpu.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
