"""Built-in LayerCacheCodecs for all 5 attention architectures + GenericStateCodec fallback."""

from __future__ import annotations

from typing import Any, Optional

from localkvflash.core.codecs.base import (
    LayerCacheCodec,
    LayerStateBundle,
    TensorBlob,
    array_to_raw_bytes,
    dequantize_int8_symmetric,
    quantize_int8_symmetric,
    raw_bytes_to_array,
)


def _cls_name(obj: Any) -> str:
    return type(obj).__name__


def _slice_seq(arr: Any, token_slice: Optional[tuple[int, int]]) -> Any:
    if token_slice is None:
        return arr
    start, end = token_slice
    return arr[..., start:end, :]


def _serialize_tree(
    obj: Any,
    prefix: str,
    tensors: list[TensorBlob],
) -> Any:
    """Recursively serialize any nested list/tuple/dict containing arrays & scalars."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if type(obj).__module__.startswith("mlx.") or hasattr(obj, "tobytes"):
        dtype_name, shape, data = array_to_raw_bytes(obj)
        t_idx = len(tensors)
        tensors.append(TensorBlob(name=f"{prefix}_{t_idx}", dtype=dtype_name, shape=shape, data=data))
        return {"__tensor__": t_idx}
    if isinstance(obj, tuple):
        return {"__tuple__": [_serialize_tree(x, f"{prefix}_t{i}", tensors) for i, x in enumerate(obj)]}
    if isinstance(obj, list):
        return [_serialize_tree(x, f"{prefix}_l{i}", tensors) for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        return {
            "__dict__": {
                str(k): _serialize_tree(v, f"{prefix}_d{k}", tensors) for k, v in obj.items()
            }
        }
    raise TypeError(f"Unsupported object in state tree: {type(obj)}")


def _deserialize_tree(node: Any, tensors: list[TensorBlob], as_mlx: bool) -> Any:
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, list):
        return [_deserialize_tree(x, tensors, as_mlx) for x in node]
    if isinstance(node, dict):
        if "__tensor__" in node:
            tb = tensors[int(node["__tensor__"])]
            return raw_bytes_to_array(tb.dtype, tb.shape, tb.data, as_mlx=as_mlx)
        if "__tuple__" in node:
            return tuple(_deserialize_tree(x, tensors, as_mlx) for x in node["__tuple__"])
        if "__dict__" in node:
            return {k: _deserialize_tree(v, tensors, as_mlx) for k, v in node["__dict__"].items()}
        return {k: _deserialize_tree(v, tensors, as_mlx) for k, v in node.items()}
    return node


class QuantizedKVCodec(LayerCacheCodec):
    """Codec for mlx-lm native QuantizedKVCache (zero re-quantization overhead)."""

    name = "quantized_kv"
    can_truncate = True

    def matches(self, cache_obj: Any) -> bool:
        return _cls_name(cache_obj) == "QuantizedKVCache"

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "native_q8",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        offset = int(getattr(cache_obj, "offset", 0))
        start, end = token_slice if token_slice is not None else (0, offset)
        end = min(end, offset)

        tensors: list[TensorBlob] = []
        keys_tuple = getattr(cache_obj, "keys", None)
        vals_tuple = getattr(cache_obj, "values", None)
        if keys_tuple is not None and vals_tuple is not None and end > start:
            for side_name, tup in (("k", keys_tuple), ("v", vals_tuple)):
                for part_idx, arr in enumerate(tup):
                    sliced = _slice_seq(arr, (start, end))
                    dtype_name, shape, data = array_to_raw_bytes(sliced)
                    tensors.append(
                        TensorBlob(
                            name=f"{side_name}_{part_idx}",
                            dtype=dtype_name,
                            shape=shape,
                            data=data,
                        )
                    )

        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=True,
            tensors=tensors,
            meta={
                "offset": end - start,
                "group_size": int(getattr(cache_obj, "group_size", 64)),
                "bits": int(getattr(cache_obj, "bits", 8)),
                "mode": getattr(cache_obj, "mode", "affine"),
                "k_arity": len(keys_tuple) if keys_tuple is not None else 0,
                "v_arity": len(vals_tuple) if vals_tuple is not None else 0,
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        k_arity = int(bundle.meta.get("k_arity", 3))
        v_arity = int(bundle.meta.get("v_arity", 3))
        offset = int(bundle.meta.get("offset", 0))

        k_parts = [
            raw_bytes_to_array(tb.dtype, tb.shape, tb.data, as_mlx=as_mlx)
            for tb in bundle.tensors[:k_arity]
        ]
        v_parts = [
            raw_bytes_to_array(tb.dtype, tb.shape, tb.data, as_mlx=as_mlx)
            for tb in bundle.tensors[k_arity : k_arity + v_arity]
        ]

        if target_cache is None and as_mlx:
            from mlx_lm.models.cache import QuantizedKVCache

            target_cache = QuantizedKVCache(
                group_size=int(bundle.meta.get("group_size", 64)),
                bits=int(bundle.meta.get("bits", 8)),
            )

        if target_cache is not None:
            if k_parts and v_parts:
                target_cache.keys = tuple(k_parts)
                target_cache.values = tuple(v_parts)
                target_cache.offset = offset
            return target_cache

        return {"keys": tuple(k_parts), "values": tuple(v_parts), "offset": offset}


class StandardKVCodec(LayerCacheCodec):
    """Codec for standard KVCache & ConcatenateKVCache (BF16/FP16 lossless or symmetric INT8)."""

    name = "standard_kv"
    can_truncate = True

    def matches(self, cache_obj: Any) -> bool:
        return _cls_name(cache_obj) in ("KVCache", "ConcatenateKVCache")

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        offset = int(getattr(cache_obj, "offset", 0))
        start, end = token_slice if token_slice is not None else (0, offset)
        end = min(end, offset)

        keys = getattr(cache_obj, "keys", None)
        values = getattr(cache_obj, "values", None)
        tensors: list[TensorBlob] = []
        used_quant = "none"

        if keys is not None and values is not None and end > start:
            k_slice = _slice_seq(keys, (start, end))
            v_slice = _slice_seq(values, (start, end))

            if quant_mode == "int8":
                used_quant = "int8"
                for side_name, arr in (("k", k_slice), ("v", v_slice)):
                    qb, sb, qshape, sshape, orig_dt = quantize_int8_symmetric(arr)
                    tensors.append(
                        TensorBlob(
                            name=f"{side_name}_q",
                            dtype="int8",
                            shape=qshape,
                            data=qb,
                            quant={"orig_dtype": orig_dt},
                        )
                    )
                    tensors.append(
                        TensorBlob(
                            name=f"{side_name}_s",
                            dtype="float16",
                            shape=sshape,
                            data=sb,
                        )
                    )
            else:
                for side_name, arr in (("k", k_slice), ("v", v_slice)):
                    dt, shape, data = array_to_raw_bytes(arr)
                    tensors.append(TensorBlob(name=side_name, dtype=dt, shape=shape, data=data))

        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=True,
            tensors=tensors,
            meta={"offset": max(0, end - start), "quant": used_quant},
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        offset = int(bundle.meta.get("offset", 0))
        qmode = bundle.meta.get("quant", "none")

        keys = None
        values = None
        if bundle.tensors:
            if qmode == "int8":
                kq, ks, vq, vs = bundle.tensors[:4]
                keys = dequantize_int8_symmetric(
                    kq.data, ks.data, kq.shape, ks.shape, kq.quant["orig_dtype"], as_mlx=as_mlx
                )
                values = dequantize_int8_symmetric(
                    vq.data, vs.data, vq.shape, vs.shape, vq.quant["orig_dtype"], as_mlx=as_mlx
                )
            else:
                kt, vt = bundle.tensors[:2]
                keys = raw_bytes_to_array(kt.dtype, kt.shape, kt.data, as_mlx=as_mlx)
                values = raw_bytes_to_array(vt.dtype, vt.shape, vt.data, as_mlx=as_mlx)

        if target_cache is None and as_mlx:
            if bundle.cache_class == "ConcatenateKVCache":
                from mlx_lm.models.cache import ConcatenateKVCache

                target_cache = ConcatenateKVCache()
            else:
                from mlx_lm.models.cache import KVCache

                target_cache = KVCache()

        if target_cache is not None:
            if keys is not None and values is not None:
                target_cache.keys = keys
                target_cache.values = values
                target_cache.offset = offset
            return target_cache

        return {"keys": keys, "values": values, "offset": offset}


class MLALatentCodec(LayerCacheCodec):
    """Codec for MLA compressed latent KV caches (e.g. DeepSeek-V3/R1, Kimi K2)."""

    name = "mla_latent"
    can_truncate = True

    def matches(self, cache_obj: Any) -> bool:
        return "MLA" in _cls_name(cache_obj)

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        tensors: list[TensorBlob] = []
        state = getattr(cache_obj, "state", None)
        tree = _serialize_tree(state, f"mla_{layer_idx}", tensors)
        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=True,
            tensors=tensors,
            meta={
                "tree": tree,
                "offset": getattr(cache_obj, "offset", None),
                "meta_state": getattr(cache_obj, "meta_state", None),
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        state = _deserialize_tree(bundle.meta["tree"], bundle.tensors, as_mlx=as_mlx)
        if target_cache is not None:
            target_cache.state = state
            if bundle.meta.get("meta_state") is not None and hasattr(target_cache, "meta_state"):
                target_cache.meta_state = bundle.meta["meta_state"]
            return target_cache
        return state


class RecurrentStateCodec(LayerCacheCodec):
    """Codec for ArraysCache (Linear Attention / SSM / GatedDeltaNet / Qwen4 PLE)."""

    name = "recurrent_state"
    can_truncate = False

    def matches(self, cache_obj: Any) -> bool:
        return _cls_name(cache_obj) == "ArraysCache"

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        # Always preserve full original precision (fp32/bf16/int32) for recurrent states
        tensors: list[TensorBlob] = []
        state = getattr(cache_obj, "state", None)
        tree = _serialize_tree(state, f"rec_{layer_idx}", tensors)
        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=False,
            tensors=tensors,
            meta={
                "tree": tree,
                "meta_state": getattr(cache_obj, "meta_state", None),
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        state = _deserialize_tree(bundle.meta["tree"], bundle.tensors, as_mlx=as_mlx)
        if target_cache is not None:
            target_cache.state = state
            if bundle.meta.get("meta_state") is not None and hasattr(target_cache, "meta_state"):
                target_cache.meta_state = bundle.meta["meta_state"]
            return target_cache
        return state


class RotatingKVCodec(LayerCacheCodec):
    """Codec for sliding-window RotatingKVCache (Gemma 2/3/4, Mistral)."""

    name = "rotating_kv"
    can_truncate = False

    def matches(self, cache_obj: Any) -> bool:
        return "Rotating" in _cls_name(cache_obj)

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        tensors: list[TensorBlob] = []
        state = getattr(cache_obj, "state", None)
        tree = _serialize_tree(state, f"swa_{layer_idx}", tensors)
        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=False,
            tensors=tensors,
            meta={
                "tree": tree,
                "meta_state": getattr(cache_obj, "meta_state", None),
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        state = _deserialize_tree(bundle.meta["tree"], bundle.tensors, as_mlx=as_mlx)
        if target_cache is None and as_mlx and isinstance(state, (tuple, list)) and len(state) >= 5:
            from mlx_lm.models.cache import RotatingKVCache

            target_cache = RotatingKVCache(max_size=int(state[4]), keep=int(state[3]))
        if target_cache is not None:
            target_cache.state = state
            if bundle.meta.get("meta_state") is not None and hasattr(target_cache, "meta_state"):
                target_cache.meta_state = bundle.meta["meta_state"]
            return target_cache
        return state


class ChunkedKVCodec(LayerCacheCodec):
    """Codec for ChunkedKVCache (Llama 4 iRoPE / chunked local attention)."""

    name = "chunked_kv"
    can_truncate = False

    def matches(self, cache_obj: Any) -> bool:
        return _cls_name(cache_obj) == "ChunkedKVCache"

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        tensors: list[TensorBlob] = []
        state = getattr(cache_obj, "state", None)
        tree = _serialize_tree(state, f"chunk_{layer_idx}", tensors)
        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=False,
            tensors=tensors,
            meta={
                "tree": tree,
                "chunk_size": int(getattr(cache_obj, "chunk_size", 8192)),
                "meta_state": getattr(cache_obj, "meta_state", None),
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        state = _deserialize_tree(bundle.meta["tree"], bundle.tensors, as_mlx=as_mlx)
        if target_cache is None and as_mlx:
            from mlx_lm.models.cache import ChunkedKVCache

            target_cache = ChunkedKVCache(chunk_size=int(bundle.meta.get("chunk_size", 8192)))
        if target_cache is not None:
            target_cache.state = state
            if bundle.meta.get("meta_state") is not None and hasattr(target_cache, "meta_state"):
                target_cache.meta_state = bundle.meta["meta_state"]
            return target_cache
        return state


class CacheListCodec(LayerCacheCodec):
    """Composite codec for CacheList (e.g. Qwen4 full_attention = [Main KV, Indexer KV])."""

    name = "cache_list"
    can_truncate = True

    def __init__(self, registry: "CodecRegistry") -> None:
        self._registry = registry

    def matches(self, cache_obj: Any) -> bool:
        return _cls_name(cache_obj) == "CacheList"

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        sub_caches = list(getattr(cache_obj, "caches", []))
        sub_metas: list[dict[str, Any]] = []
        all_tensors: list[TensorBlob] = []
        all_trimmable = True

        for s_idx, sub in enumerate(sub_caches):
            sub_codec = self._registry.resolve(sub)
            all_trimmable = all_trimmable and sub_codec.can_truncate
            # Preserve Indexer sub-cache (s_idx >= 1) in full precision when quant_mode == int8
            sub_quant = quant_mode if s_idx == 0 else "none"
            sub_bundle = sub_codec.export_state(
                layer_idx=layer_idx,
                cache_obj=sub,
                quant_mode=sub_quant,
                token_slice=token_slice if sub_codec.can_truncate else None,
            )
            t_start = len(all_tensors)
            all_tensors.extend(sub_bundle.tensors)
            t_end = len(all_tensors)
            sub_metas.append(
                {
                    "sub_idx": s_idx,
                    "codec": sub_bundle.codec_name,
                    "cache_class": sub_bundle.cache_class,
                    "can_truncate": sub_bundle.can_truncate,
                    "meta": sub_bundle.meta,
                    "tensor_range": [t_start, t_end],
                }
            )

        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=all_trimmable,
            tensors=all_tensors,
            meta={"sub_caches": sub_metas},
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        sub_metas = bundle.meta["sub_caches"]
        existing_subs = list(getattr(target_cache, "caches", [])) if target_cache is not None else []
        rebuilt_subs = []

        for idx, sm in enumerate(sub_metas):
            t0, t1 = sm["tensor_range"]
            sub_bundle = LayerStateBundle(
                layer_idx=bundle.layer_idx,
                codec_name=sm["codec"],
                cache_class=sm["cache_class"],
                can_truncate=bool(sm["can_truncate"]),
                tensors=bundle.tensors[t0:t1],
                meta=sm["meta"],
            )
            sub_codec = self._registry.get_by_name(sm["codec"])
            # If the persisted sub-cache is QuantizedKVCache but target has plain KVCache, recreate
            sub_target = existing_subs[idx] if idx < len(existing_subs) else None
            if sub_target is not None and _cls_name(sub_target) != sm["cache_class"]:
                sub_target = None
            rebuilt = sub_codec.import_state(sub_bundle, target_cache=sub_target, as_mlx=as_mlx)
            rebuilt_subs.append(rebuilt)

        if target_cache is not None:
            target_cache.caches = rebuilt_subs
            return target_cache
        return rebuilt_subs


class GenericStateCodec(LayerCacheCodec):
    """Universal lossless fallback codec for any unknown/future cache class."""

    name = "generic_state"
    can_truncate = False

    def matches(self, cache_obj: Any) -> bool:
        return True

    def export_state(
        self,
        layer_idx: int,
        cache_obj: Any,
        quant_mode: str = "none",
        token_slice: Optional[tuple[int, int]] = None,
    ) -> LayerStateBundle:
        tensors: list[TensorBlob] = []
        state = getattr(cache_obj, "state", None)
        tree = _serialize_tree(state, f"gen_{layer_idx}", tensors)
        return LayerStateBundle(
            layer_idx=layer_idx,
            codec_name=self.name,
            cache_class=_cls_name(cache_obj),
            can_truncate=False,
            tensors=tensors,
            meta={
                "tree": tree,
                "offset": getattr(cache_obj, "offset", None),
                "meta_state": getattr(cache_obj, "meta_state", None),
            },
        )

    def import_state(
        self,
        bundle: LayerStateBundle,
        target_cache: Any = None,
        as_mlx: bool = True,
    ) -> Any:
        state = _deserialize_tree(bundle.meta["tree"], bundle.tensors, as_mlx=as_mlx)
        if target_cache is not None:
            if hasattr(target_cache, "state"):
                target_cache.state = state
            if bundle.meta.get("meta_state") is not None and hasattr(target_cache, "meta_state"):
                target_cache.meta_state = bundle.meta["meta_state"]
            if bundle.meta.get("offset") is not None and hasattr(target_cache, "offset"):
                try:
                    target_cache.offset = bundle.meta["offset"]
                except Exception:
                    pass
            return target_cache
        return state


class CodecRegistry:
    """Auto-introspection registry mapping runtime layer caches to codecs."""

    def __init__(self) -> None:
        self._codecs: list[LayerCacheCodec] = [
            QuantizedKVCodec(),
            StandardKVCodec(),
            MLALatentCodec(),
            RecurrentStateCodec(),
            RotatingKVCodec(),
            ChunkedKVCodec(),
            CacheListCodec(self),
            GenericStateCodec(),  # Always last as universal fallback
        ]
        self._by_name: dict[str, LayerCacheCodec] = {c.name: c for c in self._codecs}

    def register(self, codec: LayerCacheCodec) -> None:
        """Insert a custom plugin codec ahead of GenericStateCodec."""
        self._codecs.insert(-1, codec)
        self._by_name[codec.name] = codec

    def resolve(self, cache_obj: Any) -> LayerCacheCodec:
        for codec in self._codecs:
            if codec.matches(cache_obj):
                return codec
        return self._by_name["generic_state"]

    def get_by_name(self, name: str) -> LayerCacheCodec:
        return self._by_name[name]

    def is_cache_truncatable(self, cache_obj: Any) -> bool:
        """Recursively determine whether a runtime layer cache supports arbitrary prefix slicing."""
        if _cls_name(cache_obj) == "CacheList":
            subs = list(getattr(cache_obj, "caches", []))
            return all(self.is_cache_truncatable(sub) for sub in subs)
        return self.resolve(cache_obj).can_truncate

    def has_non_truncatable_layers(self, prompt_cache: list[Any]) -> bool:
        """Return True if any layer requires semantic State Checkpoints (hybrid/SWA/SSM/chunked)."""
        for lc in prompt_cache:
            if not self.is_cache_truncatable(lc):
                return True
        return False


def assemble_kv_layer_fast(
    bundles: list[LayerStateBundle],
    registry: CodecRegistry,
    target_template: Any = None,
    as_mlx: bool = True,
) -> Any:
    """Fast pre-allocated assembly of N block bundles for one truncatable layer (Phase 2B).

    Instead of creating N*layers tiny mx.arrays and calling mx.concatenate (O(N) graph nodes),
    allocates one contiguous NumPy buffer per tensor slot, copies raw memoryviews directly into
    their token slice offsets, and performs a single mx.array() conversion per layer.
    """
    if not bundles:
        return target_template
    if len(bundles) == 1:
        codec = registry.get_by_name(bundles[0].codec_name)
        tgt = target_template
        if tgt is not None and _cls_name(tgt) != bundles[0].cache_class:
            tgt = None
        return codec.import_state(bundles[0], target_cache=tgt, as_mlx=as_mlx)

    import numpy as np
    from localkvflash.core.codecs.base import _NP_DTYPE_MAP

    first = bundles[0]
    cname = first.codec_name

    # Composite CacheList: assemble each sub-cache independently with pre-allocation
    if cname == "cache_list":
        n_subs = len(first.meta["sub_caches"])
        existing_subs = list(getattr(target_template, "caches", [])) if target_template is not None else []
        rebuilt_subs = []
        for s_idx in range(n_subs):
            sub_bundles: list[LayerStateBundle] = []
            for b in bundles:
                sm = b.meta["sub_caches"][s_idx]
                t0, t1 = sm["tensor_range"]
                sub_bundles.append(
                    LayerStateBundle(
                        layer_idx=b.layer_idx,
                        codec_name=sm["codec"],
                        cache_class=sm["cache_class"],
                        can_truncate=bool(sm["can_truncate"]),
                        tensors=b.tensors[t0:t1],
                        meta=sm["meta"],
                    )
                )
            sub_tgt = existing_subs[s_idx] if s_idx < len(existing_subs) else None
            rebuilt_subs.append(
                assemble_kv_layer_fast(sub_bundles, registry, target_template=sub_tgt, as_mlx=as_mlx)
            )
        if target_template is not None:
            target_template.caches = rebuilt_subs
            return target_template
        if as_mlx:
            from mlx_lm.models.cache import CacheList

            return CacheList(*rebuilt_subs)
        return rebuilt_subs

    # Fast pre-allocated path for QuantizedKVCache and Standard KVCache (unquantized or int8)
    if cname in ("quantized_kv", "standard_kv") and all(len(b.tensors) > 0 for b in bundles):
        n_tensors = len(first.tensors)
        total_seq = sum(int(b.meta.get("offset", b.tensors[0].shape[-2])) for b in bundles)

        # Pre-allocate one contiguous buffer per tensor index across all blocks
        merged_np: list[np.ndarray] = []
        dtypes: list[str] = []
        quants: list[Optional[dict[str, Any]]] = []
        for t_i in range(n_tensors):
            t0 = first.tensors[t_i]
            dt_name = t0.dtype
            np_dt = _NP_DTYPE_MAP.get(dt_name)
            if np_dt is None:
                np_dt = np.dtype(dt_name)
            full_shape = list(t0.shape)
            full_shape[-2] = total_seq
            buf = np.empty(full_shape, dtype=np_dt)
            cursor = 0
            for b in bundles:
                tb = b.tensors[t_i]
                seg_len = int(tb.shape[-2])
                view = np.frombuffer(tb.data, dtype=np_dt).reshape(tb.shape)
                buf[..., cursor : cursor + seg_len, :] = view
                cursor += seg_len
            merged_np.append(buf)
            dtypes.append(dt_name)
            quants.append(t0.quant)

        def _to_target_array(arr_np: np.ndarray, dt_name: str) -> Any:
            if not as_mlx:
                return arr_np
            import mlx.core as mx

            if dt_name == "bfloat16":
                return mx.array(arr_np).view(mx.bfloat16)
            return mx.array(arr_np)

        if cname == "quantized_kv":
            k_arity = int(first.meta.get("k_arity", 3))
            v_arity = int(first.meta.get("v_arity", 3))
            k_parts = tuple(_to_target_array(merged_np[i], dtypes[i]) for i in range(k_arity))
            v_parts = tuple(
                _to_target_array(merged_np[k_arity + i], dtypes[k_arity + i]) for i in range(v_arity)
            )
            tgt = target_template
            if (tgt is None or _cls_name(tgt) != "QuantizedKVCache") and as_mlx:
                from mlx_lm.models.cache import QuantizedKVCache

                tgt = QuantizedKVCache(
                    group_size=int(first.meta.get("group_size", 64)),
                    bits=int(first.meta.get("bits", 8)),
                )
            if tgt is not None:
                tgt.keys = k_parts
                tgt.values = v_parts
                tgt.offset = total_seq
                return tgt
            return {"keys": k_parts, "values": v_parts, "offset": total_seq}

        # standard_kv
        qmode = first.meta.get("quant", "none")
        if qmode == "int8":
            keys = dequantize_int8_symmetric(
                merged_np[0].tobytes(),
                merged_np[1].tobytes(),
                list(merged_np[0].shape),
                list(merged_np[1].shape),
                quants[0]["orig_dtype"],
                as_mlx=as_mlx,
            )
            values = dequantize_int8_symmetric(
                merged_np[2].tobytes(),
                merged_np[3].tobytes(),
                list(merged_np[2].shape),
                list(merged_np[3].shape),
                quants[2]["orig_dtype"],
                as_mlx=as_mlx,
            )
        else:
            keys = _to_target_array(merged_np[0], dtypes[0])
            values = _to_target_array(merged_np[1], dtypes[1])

        tgt = target_template
        expected_cls = first.cache_class if first.cache_class in ("KVCache", "ConcatenateKVCache") else "KVCache"
        if (tgt is None or _cls_name(tgt) != expected_cls) and as_mlx:
            if expected_cls == "ConcatenateKVCache":
                from mlx_lm.models.cache import ConcatenateKVCache

                tgt = ConcatenateKVCache()
            else:
                from mlx_lm.models.cache import KVCache

                tgt = KVCache()
        if tgt is not None:
            tgt.keys = keys
            tgt.values = values
            tgt.offset = total_seq
            return tgt
        return {"keys": keys, "values": values, "offset": total_seq}

    # Fallback: per-chunk import + concat
    codec = registry.get_by_name(cname)
    chunks = [codec.import_state(b, target_cache=None, as_mlx=as_mlx) for b in bundles]
    return concat_kv_caches(chunks, as_mlx=as_mlx)


def concat_kv_caches(caches_seq: list[Any], as_mlx: bool = True) -> Any:
    """Concatenate a sequence of restored single-block KV caches along the token axis (-2)."""
    if not caches_seq:
        return None
    if len(caches_seq) == 1:
        return caches_seq[0]

    first = caches_seq[0]
    cname = _cls_name(first)

    if cname == "CacheList":
        n_subs = len(first.caches)
        merged_subs = [
            concat_kv_caches([c.caches[s] for c in caches_seq], as_mlx=as_mlx)
            for s in range(n_subs)
        ]
        first.caches = merged_subs
        return first

    if as_mlx:
        import mlx.core as mx

        if cname == "QuantizedKVCache":
            k_arity = len(first.keys)
            v_arity = len(first.values)
            first.keys = tuple(
                mx.concatenate([c.keys[i] for c in caches_seq], axis=-2) for i in range(k_arity)
            )
            first.values = tuple(
                mx.concatenate([c.values[i] for c in caches_seq], axis=-2) for i in range(v_arity)
            )
            first.offset = sum(int(c.offset) for c in caches_seq)
            return first

        if cname in ("KVCache", "ChunkedKVCache", "ConcatenateKVCache"):
            first.keys = mx.concatenate([c.keys for c in caches_seq], axis=-2)
            first.values = mx.concatenate([c.values for c in caches_seq], axis=-2)
            first.offset = sum(int(c.offset) for c in caches_seq)
            return first

    # Pure numpy / dict fallback for unit testing without MLX
    if isinstance(first, dict) and "keys" in first:
        import numpy as np

        if isinstance(first["keys"], tuple):
            keys = tuple(
                np.concatenate([c["keys"][i] for c in caches_seq], axis=-2)
                for i in range(len(first["keys"]))
            )
            values = tuple(
                np.concatenate([c["values"][i] for c in caches_seq], axis=-2)
                for i in range(len(first["values"]))
            )
        else:
            keys = np.concatenate([c["keys"] for c in caches_seq], axis=-2)
            values = np.concatenate([c["values"] for c in caches_seq], axis=-2)
        return {
            "keys": keys,
            "values": values,
            "offset": sum(int(c["offset"]) for c in caches_seq),
        }

    return caches_seq[-1]
