"""First-load Self-Probe for unknown / future open-source model architectures.

When LocalKVFlash encounters a brand-new `model_type` that isn't in the built-in Top-10
compatibility matrix, it performs a tiny 2-token `forward -> export -> import -> forward`
verification (~50-200 ms) and caches the result in SQLite keyed by `model_fingerprint`.

If native 8-bit KV quantization or prefix truncation misbehaves on the unknown model,
LocalKVFlash automatically downgrades to lossless/semantic-checkpoint mode so future
models never crash or silently corrupt outputs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from localkvflash.core.codecs import CodecRegistry, pack_bundles, unpack_bundles_zerocopy
from localkvflash.core.radix_index import RadixIndex


@dataclass(frozen=True)
class ProbeReport:
    model_fp: str
    model_type: str
    native_q8_ok: bool
    roundtrip_ok: bool
    max_logit_diff: float
    recommended_quant_mode: str  # "native_q8" | "int8" | "none"
    force_semantic_checkpoint: bool
    used_cached: bool
    elapsed_ms: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_fp": self.model_fp,
            "model_type": self.model_type,
            "native_q8_ok": self.native_q8_ok,
            "roundtrip_ok": self.roundtrip_ok,
            "max_logit_diff": round(self.max_logit_diff, 6),
            "recommended_quant_mode": self.recommended_quant_mode,
            "force_semantic_checkpoint": self.force_semantic_checkpoint,
            "used_cached": self.used_cached,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "notes": self.notes,
        }


def run_mlx_self_probe(
    model: Any,
    model_fp: str,
    model_type: str,
    make_cache_fn: Callable[[], list[Any]],
    codecs: CodecRegistry,
    index: Optional[RadixIndex] = None,
    requested_quant_mode: str = "native_q8",
    probe_tokens: tuple[int, int, int] = (1, 2, 3),
    logit_tolerance: float = 0.05,
) -> ProbeReport:
    """Verify cache forward + codec round-trip on an unknown model; caches outcome in SQLite."""
    t0 = time.perf_counter()

    if index is not None:
        cached = index.get_model_probe(model_fp)
        if cached is not None:
            return ProbeReport(
                model_fp=model_fp,
                model_type=str(cached.get("model_type", model_type)),
                native_q8_ok=bool(cached.get("native_q8_ok", True)),
                roundtrip_ok=bool(cached.get("roundtrip_ok", True)),
                max_logit_diff=float(cached.get("max_logit_diff", 0.0)),
                recommended_quant_mode=str(cached.get("recommended_quant_mode", requested_quant_mode)),
                force_semantic_checkpoint=bool(cached.get("force_semantic_checkpoint", False)),
                used_cached=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                notes=str(cached.get("notes", "cached")),
            )

    import mlx.core as mx

    native_q8_ok = requested_quant_mode == "native_q8"
    roundtrip_ok = False
    max_diff = float("inf")
    rec_quant = requested_quant_mode
    force_semantic = False
    notes_list: list[str] = []

    try:
        # 1. Forward 2 prefix tokens into live cache
        c_live = make_cache_fn()
        x_pref = mx.array([[probe_tokens[0], probe_tokens[1]]])
        _ = model(x_pref, cache=c_live)
        mx.eval(_)

        # 2. Export all layers via CodecRegistry -> pack -> unpack -> import into fresh cache
        bundles = []
        for idx_l, lc in enumerate(c_live):
            codec = codecs.resolve(lc)
            q = "none" if not codecs.is_cache_truncatable(lc) else requested_quant_mode
            bundles.append(codec.export_state(idx_l, lc, quant_mode=q))

        manifest, payload = pack_bundles(bundles)
        restored_bundles = unpack_bundles_zerocopy(manifest, payload)
        c_restored = make_cache_fn()
        for b in restored_bundles:
            c_codec = codecs.get_by_name(b.codec_name)
            c_restored[b.layer_idx] = c_codec.import_state(
                b, target_cache=c_restored[b.layer_idx], as_mlx=True
            )

        # 3. Compare next-token logits on both caches
        x_next = mx.array([[probe_tokens[2]]])
        l_live = model(x_next, cache=c_live)
        l_rest = model(x_next, cache=c_restored)
        mx.eval(l_live, l_rest)

        diff_arr = mx.max(mx.abs(l_live[:, -1, :].astype(mx.float32) - l_rest[:, -1, :].astype(mx.float32)))
        max_diff = float(diff_arr.item())
        roundtrip_ok = max_diff <= logit_tolerance
        if not roundtrip_ok:
            notes_list.append(f"roundtrip diff={max_diff:.4f} > {logit_tolerance}; downgrading to safe lossless")
            native_q8_ok = False
            rec_quant = "none"
            force_semantic = True
        else:
            notes_list.append(f"verified roundtrip diff={max_diff:.6f}")

        del c_live, c_restored, l_live, l_rest
        mx.clear_cache()
    except Exception as exc:
        notes_list.append(f"probe caught {type(exc).__name__}: {exc}; downgrading to safe lossless")
        native_q8_ok = False
        roundtrip_ok = False
        max_diff = -1.0
        rec_quant = "none"
        force_semantic = True

    report = ProbeReport(
        model_fp=model_fp,
        model_type=model_type,
        native_q8_ok=native_q8_ok,
        roundtrip_ok=roundtrip_ok,
        max_logit_diff=max_diff if max_diff != float("inf") else -1.0,
        recommended_quant_mode=rec_quant,
        force_semantic_checkpoint=force_semantic,
        used_cached=False,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        notes="; ".join(notes_list),
    )

    if index is not None:
        index.put_model_probe(model_fp, report.to_dict())

    return report
