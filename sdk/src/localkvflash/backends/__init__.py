"""Inference backend adapters for LocalKVFlash."""

from localkvflash.backends.base import CacheBackend, GenerationMetrics, GenerationResult

__all__ = ["CacheBackend", "GenerationMetrics", "GenerationResult"]
