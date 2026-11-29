"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(dev: torch.device):
    """The mixed-precision format for this device: bfloat16 on GPUs that really have it
    (compute capability 8+: A100, L4), float16 on older ones (T4), none on the CPU."""
    if dev.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16


def autocast(dev: torch.device, enabled: bool = True):
    """Mixed precision in the format amp_dtype picks; full precision when disabled or on the CPU."""
    dtype = amp_dtype(dev) if enabled else None
    return torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)
