from .base import Completion, LLMBackend
from .mock import MockBackend

__all__ = ["Completion", "LLMBackend", "MockBackend", "get_backend"]


def get_backend(kind: str = "mock", **kw):
    """Construct a backend by name. `hf` is imported lazily so the test suite
    runs with neither transformers nor a GPU present."""
    if kind == "mock":
        return MockBackend(**kw)
    if kind == "hf":
        from .hf import HFBackend
        return HFBackend(**kw)
    raise ValueError(f"unknown backend: {kind!r}")
