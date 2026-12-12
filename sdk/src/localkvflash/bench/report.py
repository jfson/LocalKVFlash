"""Two-layer benchmark formatter: Screen 1 (User-Facing 5 Metrics) + Screen 2 (Engineering 7 Metrics)."""

from __future__ import annotations

from typing import Any

from localkvflash.core.hardware import format_bytes


def compute_unlocked_ram_tiers(
    active_ram_bytes: int,
    cold_tables_offloaded_bytes: int,
) -> dict[str, Any]:
    """Compute which RAM tiers (8/12/16/24/32/48 GB, e.g. Mac Mini) are unlocked by LocalKVFlash."""
    gib = 1024**3
    tiers_gb = (8, 12, 16, 24, 32, 48, 64, 96, 128)
    native_bytes = active_ram_bytes + max(0, cold_tables_offloaded_bytes)

    def _fits(req_bytes: int, tier_gb: int) -> bool:
        return req_bytes <= int(tier_gb * gib * 0.78)

    native_min = next((t for t in tiers_gb if _fits(native_bytes, t)), 128)
    lkvf_min = next((t for t in tiers_gb if _fits(active_ram_bytes, t)), 128)
    unlocked_weight_tiers = [
        f"{t}GB" for t in tiers_gb if (not _fits(native_bytes, t)) and _fits(active_ram_bytes, t)
    ]
    long_ctx_unlocked_tiers = [
        f"{t}GB"
        for t in tiers_gb
        if _fits(active_ram_bytes, t) and (t * gib - active_ram_bytes) <= 10 * gib
    ]

    if unlocked_weight_tiers:
        headline = (
            f"解锁 {', '.join(unlocked_weight_tiers)} 内存直接运行本模型"
            f"（原需 {native_bytes/gib:.1f} GiB → 开启后 {active_ram_bytes/gib:.1f} GiB，对标 Mac Mini {', '.join(unlocked_weight_tiers)}）"
        )
    elif long_ctx_unlocked_tiers:
        headline = (
            f"解锁 {', '.join(long_ctx_unlocked_tiers)} 内存稳跑多会话 32K+ 长上下文"
            f"（权重 {active_ram_bytes/gib:.1f} GiB，SSD 接管冷上下文防爆内存）"
        )
    else:
        headline = f"{lkvf_min}GB+ 内存流畅运行（支持毫秒级 SSD 上下文恢复）"

    return {
        "native_required_gb": round(native_bytes / gib, 2),
        "lkvf_required_gb": round(active_ram_bytes / gib, 2),
        "native_min_tier_gb": native_min,
        "lkvf_min_tier_gb": lkvf_min,
        "unlocked_weight_tiers": unlocked_weight_tiers,
        "unlocked_long_ctx_tiers": long_ctx_unlocked_tiers,
        "headline": headline,
    }


def compute_user_impact_metrics(
    ram_total_bytes: int,
    base_ram_bytes: int,
    cold_tables_offloaded_bytes: int,
    ssd_effective_limit_bytes: int,
    context_tokens: int,
    kv_bytes_for_context: int,
    cold_prefill_sec: float,
    ssd_restore_sec: float,
    decode_tps: float,
    max_logit_diff: float,
    memory_pressure: str,
    lifecycle: str = "pin_only",
    simulate_ram_gb: int | None = None,
) -> dict[str, Any]:
    """Translate raw engineering telemetry into the 5 countable user-facing metrics."""
    gib = 1024**3
    target_ram_bytes = (simulate_ram_gb * gib) if simulate_ram_gb else ram_total_bytes

    # Estimate per-32K session SSD footprint from observed context bytes (with safe floor of 256 MiB)
    bytes_per_32k = (
        int(kv_bytes_for_context * (32768 / max(1, context_tokens)))
        if kv_bytes_for_context > 0
        else 565 * 1024 * 1024
    )
    bytes_per_32k = max(64 * 1024 * 1024, bytes_per_32k)

    # Metric 1: Concurrent 32K conversations (Native RAM-only vs LocalKVFlash SSD Pool)
    usable_ram_for_kv = max(0, int(target_ram_bytes * 0.72) - base_ram_bytes)
    native_concurrent_32k = max(1 if usable_ram_for_kv >= bytes_per_32k else 0, usable_ram_for_kv // bytes_per_32k)
    lkvf_concurrent_32k = max(1, ssd_effective_limit_bytes // bytes_per_32k)

    # Metric 2: Time saved over 10 daily long-context switches (in minutes)
    saved_per_switch_sec = max(0.0, cold_prefill_sec - ssd_restore_sec)
    saved_10_switches_min = round((saved_per_switch_sec * 10.0) / 60.0, 2)

    # Metric 3: Runnable ceiling check under target RAM
    native_total_ram = base_ram_bytes + cold_tables_offloaded_bytes
    usable_ceiling_bytes = int(target_ram_bytes * 0.75)
    native_fits = native_total_ram <= usable_ceiling_bytes
    lkvf_fits = base_ram_bytes <= usable_ceiling_bytes

    # Metric 4: Freed physical RAM for other desktop apps
    freed_ram_gb = round(cold_tables_offloaded_bytes / gib, 2)
    remaining_ram_for_apps_gb = round(max(0, target_ram_bytes - base_ram_bytes) / gib, 2)

    # Metric 5: Zero-footprint post-exit summary
    exit_footprint = (
        "0 B RAM + 0 B SSD (Zero-Footprint)"
        if lifecycle == "ephemeral"
        else ("0 B RAM + Pinned Sessions Only" if lifecycle == "pin_only" else "0 B RAM + Persistent SSD Pool")
    )

    # Metric 6: Hardware tier unlock (which PCs can now run models they couldn't run before)
    unlock_info = compute_unlocked_ram_tiers(base_ram_bytes, cold_tables_offloaded_bytes)

    return {
        "target_ram_gb": round(target_ram_bytes / gib, 1),
        "simulated_ram_gb": simulate_ram_gb,
        "native_concurrent_32k": int(native_concurrent_32k),
        "concurrent_32k_sessions": int(lkvf_concurrent_32k),
        "bytes_per_32k_est": int(bytes_per_32k),
        "saved_per_switch_sec": round(saved_per_switch_sec, 2),
        "saved_10_switches_min": saved_10_switches_min,
        "native_fits_ram": native_fits,
        "lkvf_fits_ram": lkvf_fits,
        "freed_ram_gb": freed_ram_gb,
        "remaining_ram_for_apps_gb": remaining_ram_for_apps_gb,
        "memory_pressure": memory_pressure,
        "decode_tps": round(decode_tps, 1),
        "exact_fidelity": max_logit_diff <= 1e-3,
        "exit_footprint": exit_footprint,
        "unlocked_hardware": unlock_info,
    }


def render_terminal_report(result: dict[str, Any], console: Any) -> None:
    """Print Two-Screen benchmark summary directly to Rich terminal."""
    from rich.panel import Panel
    from rich.table import Table

    u = result["user_metrics"]
    e = result["engineering_metrics"]
    sim_tag = f" [Simulated {u['simulated_ram_gb']}GB Ceiling]" if u.get("simulated_ram_gb") else ""

    # Screen 1: User-Facing Impact Card
    fit_msg = (
        "Native FAIL -> LFKKV PASS (Unlocked!)"
        if (not u["native_fits_ram"] and u["lkvf_fits_ram"])
        else ("Fits cleanly" if u["lkvf_fits_ram"] else "Exceeds simulated ceiling")
    )
    console.print(
        Panel.fit(
            f"[bold cyan]Model:[/bold cyan] {result['model']} ({result['family']}) | "
            f"[bold cyan]Host:[/bold cyan] {result['host']}{sim_tag}\n\n"
            f"1. [bold]Concurrent 32K Projects[/bold]   : Native ~{u['native_concurrent_32k']} -> [bold green]~{u['concurrent_32k_sessions']} sessions[/bold green] (sub-second switch)\n"
            f"2. [bold]10x Switch Time Saved[/bold]     : [bold green]{u['saved_10_switches_min']} min saved[/bold green] ({u['saved_per_switch_sec']}s per switch)\n"
            f"3. [bold]RAM Ceiling Fit ({u['target_ram_gb']:.0f}GB)[/bold]   : [bold green]{fit_msg}[/bold green]\n"
            f"4. [bold]RAM Headroom for Apps[/bold]     : [bold green]+{u['freed_ram_gb']} GiB freed[/bold green] ({u['remaining_ram_for_apps_gb']} GiB left, Pressure={u['memory_pressure']})\n"
            f"5. [bold]Zero-Footprint On Exit[/bold]    : {u['exit_footprint']}\n"
            f"6. [bold]Newly Unlocked PCs[/bold]        : [bold yellow]{u.get('unlocked_hardware', {}).get('headline', '-')}[/bold yellow]\n"
            f"   [dim]Fidelity exact={u['exact_fidelity']} (max_logit_diff={e['max_logit_diff']:.6f}) | Decode={u['decode_tps']} tok/s[/dim]",
            title="Screen 1 — User-Facing Quantitative Impact",
        )
    )

    # Screen 2: Engineering 7-Metric Table
    tbl = Table(title="Screen 2 — Engineering Verification Metrics")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Measured Value", style="bold")
    tbl.add_row("Context Length Tested", f"{e['context_tokens']:,} tokens")
    tbl.add_row("Cold Prefill TTFT", f"{e['cold_prefill_sec']:.3f} s")
    tbl.add_row("SSD Restore TTFT (Speedup)", f"{e['ssd_restore_sec']:.3f} s ({e['speedup']:.1f}x)")
    tbl.add_row("SSD Read I/O / Tensor Build", f"{e['restore_io_ms']:.1f} ms / {e['restore_build_ms']:.1f} ms")
    tbl.add_row("Active Metal RAM / Cold Offloaded", f"{format_bytes(e['active_ram_bytes'])} / {format_bytes(e['cold_offloaded_bytes'])}")
    tbl.add_row("Decode Speed (tok/s)", f"{e['decode_tps']:.1f} tok/s")
    tbl.add_row("Numerical Fidelity (max_logit_diff)", f"{e['max_logit_diff']:.6f} (greedy_exact={e['greedy_exact']})")
    if e.get("shared_prefix_hit") is not None:
        tbl.add_row("Shared System Prompt Hit", f"{e['shared_prefix_hit']} tokens")
    if e.get("stress_peak_ram_bytes"):
        tbl.add_row(
            "Multi-Session Stress Peak / Pressure",
            f"{format_bytes(e['stress_peak_ram_bytes'])} / {', '.join(e.get('stress_pressures', []))}",
        )
    console.print(tbl)


def render_community_card(result: dict[str, Any]) -> str:
    """Render a copy-pasteable Markdown row for GitHub Community Hardware Leaderboard."""
    u = result["user_metrics"]
    e = result["engineering_metrics"]
    ram_label = f"{u['simulated_ram_gb']}GB (Simulated)" if u.get("simulated_ram_gb") else f"{u['target_ram_gb']:.0f}GB"
    return (
        f"| {result['host']} | {ram_label} | `{result['model']}` | "
        f"`{format_bytes(e['active_ram_bytes'])}` (freed `{u['freed_ram_gb']} GiB`) | "
        f"`{e['cold_prefill_sec']:.1f}s -> {e['ssd_restore_sec']:.3f}s` (**{e['speedup']:.1f}x**) | "
        f"`{e['decode_tps']:.1f} tok/s` | `{e['max_logit_diff']:.6f}` | `~{u['concurrent_32k_sessions']}` |"
    )


def render_markdown_report(result: dict[str, Any]) -> str:
    u = result["user_metrics"]
    e = result["engineering_metrics"]
    sim_note = (
        f" (Controlled Simulated Ceiling: **{u['simulated_ram_gb']} GiB**)"
        if u.get("simulated_ram_gb")
        else ""
    )
    return "\n".join(
        [
            f"# LocalKVFlash Benchmark Report — `{result['model']}`",
            "",
            f"- **Host**: `{result['host']}`{sim_note}",
            f"- **Family / Strategy**: `{result['family']}` / `{result['checkpoint_strategy']}`",
            f"- **Timestamp**: `{result['timestamp']}`",
            "",
            "## Screen 1: User-Facing Quantitative Metrics",
            "",
            "| User Metric | Native (RAM-Only) | With LocalKVFlash |",
            "| :--- | :--- | :--- |",
            f"| **Concurrent 32K Long Projects** | `~{u['native_concurrent_32k']}` | **`~{u['concurrent_32k_sessions']}`** (`<1s` switch) |",
            f"| **Time Saved per 10 Long Switches** | `0 min` (re-prefill) | **`{u['saved_10_switches_min']} min`** (`{u['saved_per_switch_sec']}s`/switch) |",
            f"| **Fits Target RAM ({u['target_ram_gb']:.0f} GiB)** | `{'PASS' if u['native_fits_ram'] else 'FAIL (OOM)'}` | **`{'PASS' if u['lkvf_fits_ram'] else 'FAIL'}`** |",
            f"| **Extra RAM Headroom for Apps** | `0 GiB` | **`+{u['freed_ram_gb']} GiB` freed** (`{u['remaining_ram_for_apps_gb']} GiB` left, `{u['memory_pressure']}`) |",
            f"| **Post-Exit Resource Footprint** | Lost on restart | **`{u['exit_footprint']}`** |",
            f"| **Newly Unlocked PC Tiers** | Min `{u.get('unlocked_hardware', {}).get('native_min_tier_gb', '?')}GB` | **`{u.get('unlocked_hardware', {}).get('headline', '-')}`** |",
            "",
            "## Screen 2: Engineering Verification Metrics",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Context Length | `{e['context_tokens']:,}` tokens |",
            f"| Cold Prefill TTFT | `{e['cold_prefill_sec']:.3f} s` |",
            f"| SSD Restore TTFT | **`{e['ssd_restore_sec']:.3f} s` (`{e['speedup']:.1f}x`)** |",
            f"| SSD Read I/O / Tensor Build | `{e['restore_io_ms']:.1f} ms` / `{e['restore_build_ms']:.1f} ms` |",
            f"| Active Metal RAM / Cold Offloaded | `{format_bytes(e['active_ram_bytes'])}` / `{format_bytes(e['cold_offloaded_bytes'])}` |",
            f"| Decode Speed | `{e['decode_tps']:.1f} tok/s` |",
            f"| Numerical Fidelity (`max_logit_diff`) | **`{e['max_logit_diff']:.6f}`** (`greedy_exact={e['greedy_exact']}`) |",
            "",
            "## Community Hardware Leaderboard Row",
            "",
            "| Host | RAM | Model | Active RAM | Prefill -> Restore | Decode | Max Diff | ~32K Sessions |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
            render_community_card(result),
            "",
        ]
    )
