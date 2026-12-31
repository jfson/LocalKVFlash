"""Unified CacheBackend abstract base class for macOS (MLX) and Windows/Linux (llama.cpp)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence


@dataclass(frozen=True)
class GenerationMetrics:
    session_id: str
    restore_source: str  # ram | ssd | miss
    total_prompt_tokens: int
    matched_tokens: int
    prefill_tokens: int
    decode_tokens: int
    restore_io_seconds: float
    restore_decode_seconds: float
    prefill_seconds: float
    ttft_seconds: float
    decode_seconds: float
    decode_tps: float
    bytes_read: int
    active_memory_bytes: int
    accelerator_mode: str = ""
    avg_tokens_per_step: float = 1.0
    tokens_per_cycle: float = 1.0
    accept_rate: float = 0.0
    draft_precision: str = ""
    circuit_breaks: int = 0
    stage_ms: Optional[dict[str, float]] = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: list[int]
    metrics: GenerationMetrics


class CacheBackend(ABC):
    """Cross-platform backend abstraction decouples Core Engine from MLX / llama.cpp."""

    name: str = "base"

    @abstractmethod
    def load(self, model_path: str) -> None:
        """Load local model weights and tokenizer."""

    @abstractmethod
    def model_fingerprint(self) -> str:
        """Return deterministic fingerprint for the loaded model + quant spec."""

    @abstractmethod
    def make_empty_cache(self) -> list[Any]:
        """Instantiate an empty per-layer prompt cache for the loaded model."""

    @abstractmethod
    def clear_device_cache(self) -> None:
        """Explicitly reclaim GPU/accelerator allocator buffers (e.g. mx.clear_cache)."""

    @abstractmethod
    def active_memory_bytes(self) -> int:
        """Return active accelerator memory bytes."""

    @abstractmethod
    def encode_messages(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> list[int]:
        """Apply chat template (including optional OpenAI tools & template kwargs) and tokenize messages."""

    @abstractmethod
    def encode_text(self, text: str) -> list[int]:
        """Tokenize raw text."""

    @abstractmethod
    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        """Detokenize token IDs to text."""

    @abstractmethod
    def generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
    ) -> GenerationResult:
        """Generate completion using tiered RAM/SSD prefix caching."""

    @abstractmethod
    def stream_generate(
        self,
        session_id: str,
        prompt_tokens: Sequence[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        persist_after_turn: bool = True,
        title: str = "",
    ) -> Iterator[tuple[str, Optional[GenerationMetrics]]]:
        """Stream generated text chunks, yielding final GenerationMetrics on the last item."""

    def architecture_info(self) -> dict[str, Any]:
        """Return runtime-introspected model architecture & cache profile."""
        return {"backend": self.name}

    def cold_table_summary(self) -> dict[str, Any]:
        """Return summary of offloaded cold lookup tables, if any."""
        return {"tables": [], "total_bytes_offloaded": 0}
