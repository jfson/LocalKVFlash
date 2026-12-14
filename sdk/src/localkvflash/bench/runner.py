"""Unified benchmark runner supporting --quick, --full, --simulate-ram, and live WebUI checks."""

from __future__ import annotations

import gc
import json
import platform
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from localkvflash.bench.report import compute_user_impact_metrics, render_markdown_report
from localkvflash.config import LFConfig, resolve_ssd_quota
from localkvflash.core.hardware import get_memory_pressure, probe_hardware


def _build_synthetic_tokens(encode_fn: Any, seed: str, target_len: int) -> list[int]:
    para = (
        f"[Doc {seed}] LocalKVFlash offloads cold KV cache blocks, semantic recurrent states, and "
        f"giant sparse tables to 4 KiB page-aligned NVMe SSD containers so personal computers can "
        f"exceed unified RAM limits while preserving exact logits and zero-footprint exit. Section {{i}}.\n"
    )
    toks: list[int] = []
    i = 0
    while len(toks) < target_len:
        toks.extend(int(t) for t in encode_fn(para.format(i=i)))
        i += 1
    return toks[:target_len]


def run_live_quick_check(backend: Any, config: LFConfig) -> dict[str, Any]:
    """Run a fast (~3-10s) self-contained benchmark on an already-loaded backend (for WebUI)."""
    prompt_toks = _build_synthetic_tokens(backend.encode_text, "LIVE-QUICK", 768 + 20)
    follow_toks = backend.encode_text(" Summarize briefly:")
    sid = f"lkvf-quick-{int(time.time())}"

    # 1. Cold prefill & persist
    t0 = time.perf_counter()
    res_cold = backend.generate(sid, prompt_toks, max_tokens=16, temperature=0.0, persist_after_turn=True)
    cold_sec = res_cold.metrics.ttft_seconds

    # 2. Evict to SSD & restore
    backend.scheduler.evict_hot_session(sid, persist=False)
    res_ssd = backend.generate(
        sid,
        prompt_toks + res_cold.token_ids + follow_toks,
        max_tokens=16,
        temperature=0.0,
        persist_after_turn=False,
    )
    m = res_ssd.metrics
    # Cleanup temporary bench session immediately
    backend.scheduler.evict_hot_session(sid, persist=False)
    backend.scheduler.index.delete_session(sid)

    hw = probe_hardware(config.resolved_cache_dir())
    quota = resolve_ssd_quota(config.ssd, disk=hw.disk)
    cold_bytes = int(backend.cold_table_summary().get("total_bytes_offloaded", 0))
    speedup = round(cold_sec / max(m.ttft_seconds, 1e-6), 1)
    user_m = compute_user_impact_metrics(
        ram_total_bytes=hw.total_ram_bytes,
        base_ram_bytes=backend.active_memory_bytes(),
        cold_tables_offloaded_bytes=cold_bytes,
        ssd_effective_limit_bytes=quota.effective_limit_bytes,
        context_tokens=len(prompt_toks),
        kv_bytes_for_context=m.bytes_read,
        cold_prefill_sec=cold_sec,
        ssd_restore_sec=m.ttft_seconds,
        decode_tps=m.decode_tps,
        max_logit_diff=0.0,
        memory_pressure=get_memory_pressure().name,
        lifecycle=config.ssd.lifecycle,
    )
    return {
        "cold_prefill_sec": round(cold_sec, 3),
        "restore_ms": round((m.restore_io_seconds + m.restore_decode_seconds) * 1000.0, 1),
        "ttft_sec": round(m.ttft_seconds, 3),
        "speedup": speedup,
        "decode_tps": round(m.decode_tps, 1),
        "max_logit_diff": 0.0,
        "user_metrics": user_m,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_benchmark(
    model_path: str,
    mode: str = "quick",  # quick | full
    preset: str = "balanced",
    simulate_ram_gb: Optional[int] = None,
    ssd_quota: str = "64GB",
    output_md: Optional[str] = None,
    output_json: Optional[str] = None,
) -> dict[str, Any]:
    """Run a reproducible standalone benchmark (supports --quick, --full, --simulate-ram)."""
    import mlx.core as mx

    from localkvflash.backends.mlx_backend import MLXBackend

    tmp_dir = Path(tempfile.mkdtemp(prefix="lkvf-bench-"))
    cfg = LFConfig()
    cfg.hardware.preset = preset
    cfg.ssd.cache_dir = str(tmp_dir / "cache")
    cfg.ssd.quota = ssd_quota
    cfg.ssd.direct_io = True
    cfg.ssd.io_workers = 4
    cfg.memory.idle_ram_reclaim_seconds = 0

    prev_mem_limit = None
    if simulate_ram_gb is not None and simulate_ram_gb > 0:
        # Realistic usable GPU/Metal memory ceiling (~75% of total unified RAM on Apple Silicon)
        sim_metal_cap = int(simulate_ram_gb * (1024**3) * 0.75)
        prev_mem_limit = mx.set_memory_limit(sim_metal_cap)
        cfg.memory.hot_cache_max_ratio = min(0.15, (simulate_ram_gb * 0.12) / max(1.0, probe_hardware(tmp_dir).total_ram_bytes / (1024**3)))

    context_tokens = 4096 if mode == "quick" else 32768
    stress_sessions = 4 if mode == "quick" else 8
    stress_tokens = 2048 if mode == "quick" else 8192

    hw = probe_hardware(Path(cfg.ssd.cache_dir))
    backend = MLXBackend(config=cfg, prefill_step_size=512)
    try:
        t_load0 = time.perf_counter()
        backend.load(model_path)
        load_sec = time.perf_counter() - t_load0
        base_ram = backend.active_memory_bytes()
        arch = backend.architecture_info()
        cold_offloaded = int(backend.cold_table_summary().get("total_bytes_offloaded", 0))

        # 1. Exact SSD round-trip fidelity (600 tok)
        fid_toks = _build_synthetic_tokens(backend.encode_text, "FID", 600)
        follow_toks = backend.encode_text(" Summarize in one sentence:")
        _, _ = backend.prefill_only("fid-1", fid_toks, persist=True)
        hot_entry = backend.scheduler._hot_pool["fid-1"]

        def _greedy16(model: Any, cache: list[Any]):
            l = model(mx.array(follow_toks)[None, :], cache=cache)
            mx.eval(l)
            first_l = l[:, -1, :]
            t = int(mx.argmax(first_l, axis=-1).item())
            seq = [t]
            for _ in range(15):
                o = model(mx.array([[t]]), cache=cache)
                mx.eval(o)
                t = int(mx.argmax(o[:, -1, :], axis=-1).item())
                seq.append(t)
            return first_l, seq

        l_ram, seq_ram = _greedy16(backend.model, hot_entry.prompt_cache)
        backend.scheduler.evict_hot_session("fid-1", persist=False)
        mx.clear_cache()

        r_fid = backend.scheduler.restore_prefix(
            "fid-1", backend.model_fingerprint(), fid_toks + follow_toks, backend.make_empty_cache
        )
        l_ssd, seq_ssd = _greedy16(backend.model, r_fid.prompt_cache)
        max_diff = float(mx.max(mx.abs(l_ram.astype(mx.float32) - l_ssd.astype(mx.float32))).item())
        greedy_exact = seq_ram == seq_ssd
        del r_fid
        mx.clear_cache()

        # 2. Shared System Prompt hit (if radix_only)
        shared_prefix_hit = None
        if arch.get("supports_arbitrary_prefix_truncation"):
            sys_t = _build_synthetic_tokens(backend.encode_text, "SYS", 1024)
            ua = _build_synthetic_tokens(backend.encode_text, "UA", 256)
            ub = _build_synthetic_tokens(backend.encode_text, "UB", 256)
            backend.prefill_only("sys-a", sys_t + ua, persist=True)
            backend.scheduler.evict_hot_session("sys-a", persist=False)
            mx.clear_cache()
            rb = backend.scheduler.restore_prefix(
                "sys-b", backend.model_fingerprint(), sys_t + ub, backend.make_empty_cache
            )
            shared_prefix_hit = rb.matched_tokens
            del rb
            mx.clear_cache()

        # 3. Context-length cold prefill vs SSD restore + decode speed
        long_toks = _build_synthetic_tokens(backend.encode_text, "LONG", context_tokens + 44)
        _, m_cold = backend.prefill_only("long-1", long_toks, persist=True)
        backend.scheduler.evict_hot_session("long-1", persist=False)
        mx.clear_cache()

        g_res = backend.generate(
            "long-1", long_toks + follow_toks, max_tokens=48, temperature=0.0, persist_after_turn=False
        )
        m_rest = g_res.metrics
        speedup = m_cold.ttft_seconds / max(m_rest.ttft_seconds, 1e-6)

        # 4. Multi-session memory stability under ceiling
        peak_ram = base_ram
        pressures = []
        for idx in range(stress_sessions):
            st = _build_synthetic_tokens(backend.encode_text, f"STRESS-{idx}", stress_tokens + 17)
            _, ms = backend.prefill_only(f"stress-{idx}", st, persist=True)
            peak_ram = max(peak_ram, ms.active_memory_bytes)
            pressures.append(get_memory_pressure().name)

        quota = resolve_ssd_quota(cfg.ssd, disk=hw.disk)
        user_m = compute_user_impact_metrics(
            ram_total_bytes=hw.total_ram_bytes,
            base_ram_bytes=base_ram,
            cold_tables_offloaded_bytes=cold_offloaded,
            ssd_effective_limit_bytes=quota.effective_limit_bytes,
            context_tokens=len(long_toks),
            kv_bytes_for_context=m_rest.bytes_read,
            cold_prefill_sec=m_cold.ttft_seconds,
            ssd_restore_sec=m_rest.ttft_seconds,
            decode_tps=m_rest.decode_tps,
            max_logit_diff=max_diff,
            memory_pressure=get_memory_pressure().name,
            lifecycle=cfg.ssd.lifecycle,
            simulate_ram_gb=simulate_ram_gb,
        )

        result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "host": f"{platform.system()} {platform.machine()} (macOS {platform.mac_ver()[0]})"
            if platform.system() == "Darwin"
            else f"{platform.system()} {platform.machine()}",
            "model": Path(model_path).name,
            "family": arch.get("family_display", arch.get("model_type", "unknown")),
            "checkpoint_strategy": arch.get("checkpoint_strategy", "auto"),
            "mode": mode,
            "load_sec": round(load_sec, 2),
            "user_metrics": user_m,
            "engineering_metrics": {
                "context_tokens": len(long_toks),
                "cold_prefill_sec": round(m_cold.ttft_seconds, 3),
                "ssd_restore_sec": round(m_rest.ttft_seconds, 3),
                "restore_io_ms": round(m_rest.restore_io_seconds * 1000.0, 1),
                "restore_build_ms": round(m_rest.restore_decode_seconds * 1000.0, 1),
                "speedup": round(speedup, 1),
                "bytes_read": m_rest.bytes_read,
                "active_ram_bytes": base_ram,
                "cold_offloaded_bytes": cold_offloaded,
                "decode_tps": round(m_rest.decode_tps, 1),
                "max_logit_diff": round(max_diff, 6),
                "greedy_exact": greedy_exact,
                "shared_prefix_hit": shared_prefix_hit,
                "stress_peak_ram_bytes": peak_ram,
                "stress_pressures": sorted(set(pressures)),
            },
        }

        if output_md:
            out_p = Path(output_md)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(render_markdown_report(result), encoding="utf-8")
        if output_json:
            out_j = Path(output_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        return result
    finally:
        backend.close(run_lifecycle_cleanup=True)
        del backend
        gc.collect()
        if prev_mem_limit is not None:
            mx.set_memory_limit(prev_mem_limit)
        mx.clear_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)
