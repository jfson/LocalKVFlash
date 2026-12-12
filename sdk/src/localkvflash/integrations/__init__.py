"""Drop-in integrations for external open-source LLM frameworks."""

from localkvflash.integrations.mlx_lm import stream_generate_with_flashkv
from localkvflash.integrations.llama_cpp import create_llama_cpp_session

__all__ = [
    "create_llama_cpp_session",
    "stream_generate_with_flashkv",
]
