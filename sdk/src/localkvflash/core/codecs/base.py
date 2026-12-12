"""Pluggable LayerCacheCodec abstractions and lossless tensor serialization helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# Supported dtype tags for zero-copy lossless serialization (including MLX bfloat16 via uint16 view)
_NP_DTYPE_MAP: dict[str, np.dtype] = {
    "float32": np.dtype("<f4"),
    "float16": np.dtype("<f2"),
    "bfloat16": np.dtype("<u2"),  # stored as raw IEEE bfloat16 uint16 bit pattern
    "int8": np.dtype("<i1"),
    "uint8": np.dtype("<u1"),
    "int16": np.dtype("<i2"),
    "uint16": np.dtype("<u2"),
    "int32": np.dtype("<i4"),
    "uint32": np.dtype("<u4"),
    "int64": np.dtype("<i8"),
    "uint64": np.dtype("<u8"),
    "bool": np.dtype("?"),
}


def array_to_raw_bytes(arr: Any) -> tuple[str, list[int], bytes]:
    """Convert an MLX array or NumPy ndarray into (dtype_name, shape, raw_bytes) losslessly."""
    # MLX array fast path (duck-typed to keep core platform-independent!)
    if type(arr).__module__.startswith("mlx."):
        import mlx.core as mx

        mx.eval(arr)
        dtype_name = str(arr.dtype).replace("mlx.core.", "")
        shape = [int(d) for d in arr.shape]
        if dtype_name == "bfloat16":
            np_arr = np.asarray(arr.view(mx.uint16))
        else:
            np_arr = np.asarray(arr)
        if not np_arr.flags["C_CONTIGUOUS"]:
            np_arr = np.ascontiguousarray(np_arr)
        return dtype_name, shape, np_arr.tobytes()

    if isinstance(arr, np.ndarray):
        dtype_name = str(arr.dtype)
        shape = [int(d) for d in arr.shape]
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return dtype_name, shape, arr.tobytes()

    raise TypeError(f"Unsupported array type for serialization: {type(arr)}")


def raw_bytes_to_array(
    dtype_name: str,
    shape: list[int],
    raw: bytes | memoryview,
    as_mlx: bool = True,
) -> Any:
    """Restore an MLX array or NumPy ndarray from raw bytes without precision loss."""
    np_dtype = _NP_DTYPE_MAP.get(dtype_name)
    if np_dtype is None:
        np_dtype = np.dtype(dtype_name)

    np_arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if not as_mlx:
        return np_arr.copy()

    import mlx.core as mx

    if dtype_name == "bfloat16":
        return mx.array(np_arr.copy()).view(mx.bfloat16)
    return mx.array(np_arr.copy())


def quantize_int8_symmetric(arr: Any) -> tuple[bytes, bytes, list[int], list[int], str]:
    """Symmetric per-last-dim INT8 quantization fallback for non-native quantized KV caches.

    Returns: (q_bytes, scale_bytes, q_shape, scale_shape, orig_dtype)
    """
    orig_dtype, shape, raw = array_to_raw_bytes(arr)
    if orig_dtype == "bfloat16":
        # Convert bfloat16 uint16 bit pattern -> float32 via bit shift
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        f32 = u32.view(np.float32)
    else:
        f32 = np.frombuffer(raw, dtype=_NP_DTYPE_MAP[orig_dtype]).reshape(shape).astype(np.float32)

    max_abs = np.max(np.abs(f32), axis=-1, keepdims=True)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(f32 / scales.astype(np.float32)), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes(), list(q.shape), list(scales.shape), orig_dtype


def dequantize_int8_symmetric(
    q_raw: bytes | memoryview,
    scale_raw: bytes | memoryview,
    q_shape: list[int],
    scale_shape: list[int],
    orig_dtype: str,
    as_mlx: bool = True,
) -> Any:
    """Restore a symmetric INT8 quantized tensor back to original dtype."""
    q = np.frombuffer(q_raw, dtype=np.int8).reshape(q_shape)
    scales = np.frombuffer(scale_raw, dtype=np.float16).reshape(scale_shape)
    if as_mlx:
        import mlx.core as mx

        qx = mx.array(q.copy()).astype(mx.float16)
        sx = mx.array(scales.copy())
        out = qx * sx
        target = getattr(mx, orig_dtype, mx.bfloat16)
        return out.astype(target)

    f32 = q.astype(np.float32) * scales.astype(np.float32)
    if orig_dtype == "bfloat16":
        u32 = f32.view(np.uint32)
        u16 = (u32 >> 16).astype(np.uint16)
        return u16
    return f32.astype(_NP_DTYPE_MAP.get(orig_dtype, np.float32))


@dataclass
class TensorBlob:
    name: str
    dtype: str
    shape: list[int]
    data: bytes | memoryview
    quant: Optional[dict[str, Any]] = None


def unpack_bundles_zerocopy(
    manifest: dict[str, Any], payload: bytes | memoryview
) -> list[LayerStateBundle]:
    """Unpack (manifest_dict, payload) using zero-copy memoryview slices into payload."""
    mv = memoryview(payload)
    bundles: list[LayerStateBundle] = []
    for entry in manifest["layers"]:
        tensors: list[TensorBlob] = []
        for te in entry["tensors"]:
            off = int(te["offset"])
            ln = int(te["length"])
            tensors.append(
                TensorBlob(
                    name=te["name"],
                    dtype=te["dtype"],
                    shape=list(te["shape"]),
                    data=mv[off : off + ln],
                    quant=te.get("quant"),
                )
            )
        bundles.append(
            LayerStateBundle(
                layer_idx=int(entry["layer_idx"]),
                codec_name=entry["codec"],
                cache_class=entry["cache_class"],
                can_truncate=bool(entry["can_truncate"]),
                tensors=tensors,
                meta=dict(entry.get("meta", {})),
            )
        )
    return bundles


@dataclass
class LayerStateBundle:
    """Complete serialized representation of one layer's cache state (tensors + metadata)."""

    layer_idx: int
    codec_name: str
    cache_class: str
    can_truncate: bool
    tensors: list[TensorBlob] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class LayerCacheCodec(ABC):
    """Pluggable codec interface for layer-level KV/State serialization."""

    name: str = "base"
    can_truncate: bool = False

    @abstractmethod
    def matches(self, cache_obj: Any) -> bool:
        """Return True if this codec handles `cache_obj`."""

    @abstractmethod
    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        """Export full state (or an incremental token slice if `can_truncate`) to a bundle."""

    @abstractmethod
    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        """Restore tensors and metadata into `target_cache` (or return reconstructed state)."""


def pack_bundles(bundles: list[LayerStateBundle]) -> tuple[dict[str, Any], bytes]:
    """Pack a list of LayerStateBundles into (manifest_dict, contiguous_payload_bytes)."""
    manifest_layers: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    cursor = 0

    for b in bundles:
        tensor_entries = []
        for t in b.tensors:
            length = len(t.data)
            tensor_entries.append(
                {
                    "name": t.name,
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "offset": cursor,
                    "length": length,
                    "quant": t.quant,
                }
            )
            chunks.append(t.data)
            cursor += length
        manifest_layers.append(
            {
                "layer_idx": b.layer_idx,
                "codec": b.codec_name,
                "cache_class": b.cache_class,
                "can_truncate": b.can_truncate,
                "meta": b.meta,
                "tensors": tensor_entries,
            }
        )

    return {"schema": 1, "layers": manifest_layers}, b"".join(chunks)


def unpack_bundles(manifest: dict[str, Any], payload: bytes | memoryview) -> list[LayerStateBundle]:
    """Unpack (manifest_dict, payload_bytes) back into LayerStateBundles."""
    mv = memoryview(payload)
    bundles: list[LayerStateBundle] = []
    for entry in manifest["layers"]:
        tensors: list[TensorBlob] = []
        for te in entry["tensors"]:
            off = int(te["offset"])
            ln = int(te["length"])
            tensors.append(
                TensorBlob(
                    name=te["name"],
                    dtype=te["dtype"],
                    shape=list(te["shape"]),
                    data=bytes(mv[off : off + ln]),
                    quant=te.get("quant"),
                )
            )
        bundles.append(
            LayerStateBundle(
                layer_idx=int(entry["layer_idx"]),
                codec_name=entry["codec"],
                cache_class=entry["cache_class"],
                can_truncate=bool(entry["can_truncate"]),
                tensors=tensors,
                meta=dict(entry.get("meta", {})),
            )
        )
    return bundles
