"""Small torch helpers, and one portability workaround worth explaining.

The cluster's default environment carries torch 2.2 compiled against NumPy 1.x
alongside NumPy 2.4, which leaves pure torch and pure NumPy each working fine
while the *bridge* between them raises "Numpy is not available". Training runs
use `nedc_03.11_pyt_2.8` (torch 2.8 + NumPy 1.26), where the bridge works, but
the tests must keep running under the default environment with no GPU and no
special setup. So every array-to-tensor conversion goes through `as_tensor`,
which uses the fast path when it exists and falls back to Python lists when it
does not.
"""

from __future__ import annotations

import random
from typing import Any, Optional

import numpy as np
import torch

_BRIDGE_OK: Optional[bool] = None


def bridge_ok() -> bool:
    """Whether `torch.from_numpy` works in this interpreter. Probed once."""
    global _BRIDGE_OK
    if _BRIDGE_OK is None:
        try:
            torch.from_numpy(np.zeros(1, dtype=np.int64))
            _BRIDGE_OK = True
        except Exception:
            _BRIDGE_OK = False
    return _BRIDGE_OK


def as_tensor(array: Any, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(array, torch.Tensor):
        return array.to(dtype)
    if isinstance(array, np.ndarray) and bridge_ok():
        return torch.from_numpy(array).to(dtype)
    return torch.tensor(np.asarray(array).tolist(), dtype=dtype)


def as_long(array: Any) -> torch.Tensor:
    return as_tensor(array, torch.long)


def as_float(array: Any) -> torch.Tensor:
    return as_tensor(array, torch.float32)


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
