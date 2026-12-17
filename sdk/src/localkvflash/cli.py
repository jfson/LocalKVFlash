"""LocalKVFlash CLI (`lkvf` / `localkvflash`)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from localkvflash import __version__
from localkvflash.config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    resolve_ssd_quota,
    save_config,
    set_config_key,
)
from localkvflash.core.hardware import (
    format_bytes,
    list_candidate_disks,
    probe_disk,
    probe_hardware,
)
from localkvflash.core.radix_index import RadixIndex
from localkvflash.core.slab_store import SlabStore

app = typer.Typer(
    name="lkvf",
    help="LocalKVFlash: Break your personal computer's RAM ceiling for local LLMs.",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Inspect and manage the SSD KV/State cache pool.")
config_app = typer.Typer(help="View or modify ~/.localkvflash/config.toml settings.")
app.add_typer(cache_app, name="cache")
app.add_typer(config_app, name="config")

console = Console()
PID_FILE = Path.home() / ".localkvflash" / "server.pid"
LOG_FILE = Path.home() / ".localkvflash" / "server.log"


def _port_in_use(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((probe_host, port)) == 0


def _read_pid() -> Optional[int]:
    if not PID_FILE.is_file():
        return None
    try:
        import psutil

        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        return pid if psutil.pid_exists(pid) else None
    except Exception:
        return None


def _api_base_url(port: Optional[int] = None, url: Optional[str] = None) -> str:
    if url:
        return url.rstrip("/")
    cfg = load_config()
    p = port or cfg.server.port
    return f"http://127.0.0.1:{p}"


def _api_request(
    method: str,
    path: str,
    *,
    payload: Optional[dict] = None,
    port: Optional[int] = None,
    url: Optional[str] = None,
    timeout: float = 15.0,
) -> dict | list:
    import json as _json

    cfg = load_config()
    base = _api_base_url(port=port, url=url)
    headers = {"Content-Type": "application/json"}
    if cfg.server.api_key:
        headers["Authorization"] = f"Bearer {cfg.server.api_key}"
    data = _json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        console.print(f"[red]HTTP {exc.code}:[/red] {body}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[yellow]LocalKVFlash server unreachable at {base}:[/yellow] {exc}")
        console.print("Start the server first with `lkvf run -d`.")
        raise typer.Exit(code=1)


def _select_model_interactive(model_arg: Optional[str]) -> str:
    """Resolve explicit path, fuzzy query, or interactive numbered picker over local models."""
    from localkvflash.core.model_discovery import discover_local_models, resolve_model_query

    if model_arg:
        resolved = resolve_model_query(model_arg)
        if resolved is not None:
            return str(resolved)
        console.print(f"[red]Model not found for query/path: {model_arg!r}[/red]")
        raise typer.Exit(code=1)

    found = discover_local_models()
    if not found:
        console.print(
            "[yellow]No local models auto-detected in LM Studio / HuggingFace / ~/models.[/yellow]\n"
            "Pass a local model directory or GGUF path explicitly, e.g. `lkvf run /path/to/model`."
        )
        raise typer.Exit(code=1)

    tbl = Table(title="Auto-Detected Local Models (Enter Number to Launch)")
    tbl.add_column("#", justify="right", style="cyan")
    tbl.add_column("Model Name", style="bold")
    tbl.add_column("Format")
    tbl.add_column("Type")
    tbl.add_column("Size", justify="right")
    tbl.add_column("Source", style="dim")
    for idx, m in enumerate(found, 1):
        tbl.add_row(str(idx), m.name, m.fmt.upper(), m.model_type, format_bytes(m.size_bytes), m.source)
    console.print(tbl)

    choice = console.input("[bold cyan]Select model [1]:[/bold cyan] ").strip() or "1"
    if not choice.isdigit() or not (1 <= int(choice) <= len(found)):
        console.print("[red]Invalid selection.[/red]")
        raise typer.Exit(code=1)
    selected = found[int(choice) - 1]
    console.print(f"[green]Selected:[/green] {selected.name} ({selected.path})")
    return str(selected.path)


def _create_backend(cfg, model_path: str):
    p = Path(model_path).expanduser()
    is_gguf = p.is_file() and p.suffix.lower() == ".gguf"
    if cfg.hardware.backend == "llama_cpp" or (cfg.hardware.backend == "auto" and is_gguf):
        from localkvflash.backends.llama_cpp_backend import LlamaCppBackend

        backend = LlamaCppBackend(config=cfg)
        backend.load(model_path)
        return backend
    if cfg.hardware.backend in ("auto", "mlx"):
        from localkvflash.backends.mlx_backend import MLXBackend

        backend = MLXBackend(config=cfg)
        backend.load(model_path)
        return backend
    raise typer.BadParameter(f"Unknown backend {cfg.hardware.backend!r}")


@app.command("run")
def cmd_run(
    model: Optional[str] = typer.Argument(None, help="Model path, fuzzy name (e.g. qwen4), or omit to pick interactively"),
    host: Optional[str] = typer.Option(None, "--host", help="Bind host (default 127.0.0.1)"),
    port: Optional[int] = typer.Option(None, "--port", help="Bind port (default 8100)"),
    lan: bool = typer.Option(False, "--lan", help="Bind 0.0.0.0 to allow LAN devices"),
    ssd_quota: Optional[str] = typer.Option(None, "--ssd-quota", help="Override SSD quota e.g. 100GB / 50% / auto"),
    preset: Optional[str] = typer.Option(None, "--preset", help="balanced | low-memory | max-fidelity"),
    draft_model: str = typer.Option("auto", "--draft-model", help="auto (auto-pair DFlash2) | none | /path/to/draft"),
    empty: bool = typer.Option(False, "--empty", help="Launch server without loading a model (load via UI/API)"),
    async_load: bool = typer.Option(False, "--async-load", help="Start UI immediately and load the optimal default model in background"),
    daemon: bool = typer.Option(False, "--daemon", "-d", help="Run in background daemon mode"),
    open_browser: bool = typer.Option(False, "--open", help="Open WebUI in default browser once ready"),
    no_ui: bool = typer.Option(False, "--no-ui", help="Disable WebUI and run headless API only"),
    ephemeral: bool = typer.Option(False, "--ephemeral", help="Zero-footprint mode: release 100% of SSD cache on exit"),
    lifecycle: Optional[str] = typer.Option(None, "--lifecycle", help="ephemeral | pin_only | persistent"),
) -> None:
    """1-click launcher: auto-detect local model + DFlash2 acceleration, start API & WebUI."""
    import threading
    import uvicorn

    from localkvflash.runtime import RuntimeController
    from localkvflash.server.api import create_app

    cfg = load_config()
    if ssd_quota is not None:
        cfg.ssd.quota = ssd_quota
    if preset is not None:
        cfg.hardware.preset = preset
    if ephemeral:
        cfg.ssd.lifecycle = "ephemeral"
    elif lifecycle is not None:
        cfg.ssd.lifecycle = lifecycle.strip().lower()
    bind_host = "0.0.0.0" if lan else (host or cfg.server.host)
    bind_port = port or cfg.server.port

    # Background daemon spawn
    if daemon:
        if _port_in_use(bind_host, bind_port):
            console.print(f"[yellow]Port {bind_port} is already in use.[/yellow] Run `lkvf status` or `lkvf stop`.")
            raise typer.Exit(code=1)
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "localkvflash.cli", "run"]
        if model:
            cmd.append(model)
        cmd.extend(["--host", bind_host, "--port", str(bind_port), "--draft-model", draft_model])
        if ssd_quota:
            cmd.extend(["--ssd-quota", ssd_quota])
        if preset:
            cmd.extend(["--preset", preset])
        if empty:
            cmd.append("--empty")
        if no_ui:
            cmd.append("--no-ui")
        if ephemeral:
            cmd.append("--ephemeral")
        elif lifecycle:
            cmd.extend(["--lifecycle", lifecycle])
        popen_kwargs: dict = {}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )
        else:
            popen_kwargs["start_new_session"] = True
        with open(LOG_FILE, "ab") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
        PID_FILE.write_text(str(proc.pid), encoding="utf-8")
        console.print(
            f"[green]LocalKVFlash daemon started[/green] (PID={proc.pid}, port={bind_port})\n"
            f"  WebUI : http://{bind_host}:{bind_port}/\n"
            f"  Logs  : {LOG_FILE}\n"
            f"  Stop  : lkvf stop"
        )
        if open_browser and not no_ui:
            url = f"http://127.0.0.1:{bind_port}/"
            for _ in range(30):
                if _port_in_use("127.0.0.1", bind_port):
                    break
                time.sleep(0.25)
            webbrowser.open(url)
        return

    resolved_model: Optional[str] = None
    if not empty:
        if model:
            resolved_model = _select_model_interactive(model)
        else:
            # Automatically pick the optimal local model (DFlash2-paired MLX fitting in RAM, else first)
            from localkvflash.core.model_registry import pick_best_default_model

            best = pick_best_default_model()
            if best is not None:
                resolved_model = str(best["path"])
                console.print(f"[green]Auto-selected optimal local model:[/green] [bold]{best['name']}[/bold]")
            else:
                console.print("[yellow]No local models detected — launching in empty-load mode (scan/import in WebUI).[/yellow]")

    hw = probe_hardware(cfg.resolved_cache_dir())
    quota = resolve_ssd_quota(cfg.ssd, disk=hw.disk)
    model_display = Path(resolved_model).name if resolved_model else "(Empty — load via WebUI)"
    console.print(
        Panel.fit(
            f"[bold cyan]LocalKVFlash v{__version__}[/bold cyan]\n"
            f"RAM        : {format_bytes(hw.total_ram_bytes)} (hot budget {int(cfg.effective_hot_cache_ratio()*100)}%)\n"
            f"SSD Pool   : {quota.summary()} | Exit={cfg.ssd.lifecycle}\n"
            f"Preset     : {cfg.hardware.preset} (kv_quant={cfg.effective_kv_quantization()})\n"
            f"OpenAI API : [bold green]http://{bind_host}:{bind_port}/v1[/bold green] (API Key: local)\n"
            f"Ollama API : [bold green]http://{bind_host}:{bind_port}[/bold green] (Model: {model_display})\n"
            f"WebUI      : {'Disabled (--no-ui)' if no_ui else f'http://{bind_host}:{bind_port}/'}",
            title="1-Click Local Engine & Client Integration",
        )
    )
    if quota.warnings:
        for w in quota.warnings:
            console.print(f"[yellow]WARN:[/yellow] {w}")

    rt = RuntimeController(config=cfg)
    if resolved_model and async_load:
        def _bg_load() -> None:
            try:
                rt.load_model(resolved_model, draft_path=draft_model)
            except Exception as exc:
                console.print(f"[red]Background model load failed:[/red] {exc}")

        threading.Thread(target=_bg_load, daemon=True).start()
    elif resolved_model:
        with console.status(f"Loading model from {resolved_model}..."):
            rt.load_model(resolved_model, draft_path=draft_model)
        assert rt.backend is not None
        arch = rt.backend.architecture_info()
        cold = rt.backend.cold_table_summary()
        acc = rt.accelerator_info()
        cold_msg = (
            f" | Cold tables offloaded: {format_bytes(cold['total_bytes_offloaded'])}"
            if cold.get("total_bytes_offloaded", 0) > 0
            else ""
        )
        acc_msg = f" | Accel: [bold green]{acc.get('mode', 'async_eval')}[/bold green]"
        if acc.get("draft_model"):
            acc_msg += f" ({acc['draft_model']})"
        console.print(
            f"[green]Model ready.[/green] Family: [cyan]{arch.get('family_display', arch.get('model_type', 'unknown'))}[/cyan] | "
            f"Layers: {arch.get('layer_count', '?')} ({arch.get('checkpoint_strategy', 'auto')}) | "
            f"Active RAM: {format_bytes(rt.backend.active_memory_bytes())}{cold_msg}{acc_msg}"
        )

    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    if open_browser and not no_ui:
        url = f"http://127.0.0.1:{bind_port}/"

        def _open_when_ready() -> None:
            for _ in range(40):
                if _port_in_use("127.0.0.1", bind_port):
                    webbrowser.open(url)
                    return
                time.sleep(0.2)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    api_app = create_app(backend=rt, config=cfg, model_name=rt.model_name, enable_webui=not no_ui)
    try:
        uvicorn.run(api_app, host=bind_host, port=bind_port, log_level="info")
    finally:
        rt.close(run_lifecycle_cleanup=True)
        try:
            if PID_FILE.is_file() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_FILE.unlink()
        except OSError:
            pass
        console.print(
            f"[green]Shutdown complete.[/green] RAM released 100% | SSD lifecycle=[cyan]{cfg.ssd.lifecycle}[/cyan]"
        )


@app.command("stop")
def cmd_stop(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Gracefully stop a running LocalKVFlash daemon (triggers Zero-Footprint cleanup)."""
    import json as _json
    import psutil

    pid = _read_pid()
    if pid is None:
        if json_out:
            print(_json.dumps({"stopped": False, "reason": "not_running"}))
        else:
            console.print("[dim]No running LocalKVFlash daemon found.[/dim]")
        return
    try:
        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except psutil.TimeoutExpired:
            proc.kill()
        if PID_FILE.is_file():
            PID_FILE.unlink(missing_ok=True)
        if json_out:
            print(_json.dumps({"stopped": True, "pid": pid}))
        else:
            console.print(f"[green]Stopped LocalKVFlash daemon (PID={pid}).[/green]")
    except (psutil.NoSuchProcess, ProcessLookupError):
        PID_FILE.unlink(missing_ok=True)
        if json_out:
            print(_json.dumps({"stopped": False, "reason": "already_stopped", "pid": pid}))
        else:
            console.print("[dim]Daemon already stopped.[/dim]")


@app.command("status")
def cmd_status(
    port: Optional[int] = typer.Option(None, "--port", help="Server port (default from config)"),
    url: Optional[str] = typer.Option(None, "--url", help="Custom base URL e.g. http://127.0.0.1:8100"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Check running LocalKVFlash daemon status, model, accelerator, and RAM/SSD usage."""
    import json as _json

    cfg = load_config()
    base = _api_base_url(port=port, url=url)
    pid = _read_pid()
    try:
        with urllib.request.urlopen(f"{base}/lkvf/status", timeout=2.0) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
        if json_out:
            data["pid"] = pid
            data["endpoint"] = f"{base}/v1"
            print(_json.dumps(data, indent=2, ensure_ascii=False))
            return
        acc = data.get("accelerator") or {}
        console.print(
            Panel.fit(
                f"Status      : [bold green]RUNNING[/bold green] (state={data.get('state')}, PID={pid or '?'})\n"
                f"Version     : v{data.get('version', __version__)}\n"
                f"Model       : [cyan]{data.get('model') or '(empty)'}[/cyan]\n"
                f"Accelerator : [green]{acc.get('mode', 'none')}[/green] (enabled={data.get('accelerator_enabled', True)})"
                + (f" ({acc.get('draft_model')})" if acc.get("draft_model") else "")
                + f"\nRAM / SSD   : {format_bytes(data.get('active_gpu_memory_bytes', 0))} model | "
                f"{format_bytes(data.get('ssd_disk_used_bytes', 0))} / {format_bytes(data.get('ssd_quota_effective_bytes', 0))} SSD\n"
                f"Endpoint    : {base}/v1",
                title="LocalKVFlash Status",
            )
        )
    except Exception:
        if json_out:
            print(_json.dumps({"running": False, "endpoint": f"{base}/v1", "pid": pid}))
            raise typer.Exit(code=1)
        console.print(f"[yellow]LocalKVFlash is not responding at {base}.[/yellow] Start with `lkvf run`.")


@app.command("import")
def cmd_import(
    path: str = typer.Argument(..., help="Local MLX directory or .gguf file path"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Manually register a local MLX model directory or .gguf file."""
    import json as _json
    from localkvflash.core.model_registry import import_model_path

    try:
        entry = import_model_path(path)
        if json_out:
            print(_json.dumps(entry, indent=2, ensure_ascii=False))
        else:
            console.print(
                f"[green]Imported:[/green] [bold]{entry['name']}[/bold] "
                f"({entry['format'].upper()}, {format_bytes(entry['size_bytes'])}) -> {entry['path']}"
            )
    except Exception as exc:
        console.print(f"[red]Import failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("chat")
def cmd_chat(
    model: Optional[str] = typer.Argument(None, help="Model path, fuzzy name, or omit to pick interactively"),
    session_id: Optional[str] = typer.Option(None, "--session", "-s", help="Session ID to create or resume"),
    ssd_quota: Optional[str] = typer.Option(None, "--ssd-quota", help="Override SSD quota e.g. 100GB"),
    preset: Optional[str] = typer.Option(None, "--preset", help="balanced | low-memory | max-fidelity"),
    max_tokens: int = typer.Option(512, "--max-tokens", help="Max tokens per reply"),
    temperature: float = typer.Option(0.0, "--temp", help="Sampling temperature (0 = greedy)"),
    ephemeral: bool = typer.Option(False, "--ephemeral", help="Zero-footprint mode: delete SSD cache on exit"),
) -> None:
    """Interactive terminal multi-session chat backed by SSD KV/State persistence."""
    resolved_model = _select_model_interactive(model)
    cfg = load_config()
    if ssd_quota is not None:
        cfg.ssd.quota = ssd_quota
    if preset is not None:
        cfg.hardware.preset = preset
    if ephemeral:
        cfg.ssd.lifecycle = "ephemeral"

    with console.status(f"Loading model {resolved_model}..."):
        backend = _create_backend(cfg, resolved_model)

    cur_sid = session_id or f"chat-{uuid.uuid4().hex[:6]}"
    history: list[dict[str, str]] = backend.scheduler.index.get_messages(cur_sid)
    arch = backend.architecture_info()
    cold = backend.cold_table_summary()
    cold_note = (
        f" | Cold offload={format_bytes(cold['total_bytes_offloaded'])}"
        if cold.get("total_bytes_offloaded", 0) > 0
        else ""
    )
    console.print(
        f"[bold green]Ready![/bold green] Family=[cyan]{arch.get('family_display', 'open')}[/cyan] | "
        f"Active RAM={format_bytes(backend.active_memory_bytes())}{cold_note}\n"
        f"Session=[cyan]{cur_sid}[/cyan] (restored {len(history)} message(s)) | "
        "Commands: /new [id], /switch <id>, /sessions, /pin, /stats, /quit"
    )
    try:
        while True:
            try:
                user_text = console.input(f"\n[bold blue][{cur_sid}] You>[/bold blue] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text:
                continue
            if user_text == "/quit":
                break
            if user_text.startswith("/new"):
                parts = user_text.split(maxsplit=1)
                cur_sid = parts[1].strip() if len(parts) > 1 else f"chat-{uuid.uuid4().hex[:6]}"
                history = []
                console.print(f"[cyan]Switched to new session {cur_sid}[/cyan]")
                continue
            if user_text.startswith("/switch "):
                cur_sid = user_text.split(maxsplit=1)[1].strip()
                history = backend.scheduler.index.get_messages(cur_sid)
                console.print(
                    f"[cyan]Switched active session to {cur_sid} (loaded {len(history)} persisted message(s))[/cyan]"
                )
                continue
            if user_text == "/sessions":
                sess_list = backend.scheduler.index.list_sessions()
                if not sess_list:
                    console.print("[dim]No persisted sessions yet.[/dim]")
                else:
                    for s in sess_list[:15]:
                        pin_tag = " [PIN]" if s.pinned else ""
                        title_tag = f" - {s.title}" if s.title else ""
                        console.print(
                            f"  [cyan]{s.session_id}[/cyan] ({s.total_tokens:,} tok, {s.location.upper()}){pin_tag}{title_tag}"
                        )
                continue
            if user_text == "/pin":
                backend.scheduler.index.set_session_pinned(cur_sid, True)
                console.print(f"[green]Pinned session {cur_sid}[/green]")
                continue
            if user_text == "/stats":
                snap = backend.scheduler.status_snapshot()
                console.print(snap)
                continue

            history.append({"role": "user", "content": user_text})
            session_title = history[0]["content"][:48] if history else ""
            prompt_tokens = backend.encode_messages(history, add_generation_prompt=True)
            console.print("[bold magenta]Assistant>[/bold magenta] ", end="")
            reply_parts: list[str] = []
            final_m = None
            for chunk, metrics in backend.stream_generate(
                session_id=cur_sid,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                persist_after_turn=True,
                title=session_title,
            ):
                if chunk:
                    console.print(chunk, end="", markup=False)
                    reply_parts.append(chunk)
                if metrics is not None:
                    final_m = metrics
            console.print()
            history.append({"role": "assistant", "content": "".join(reply_parts)})
            backend.scheduler.index.replace_messages(cur_sid, history)
            if final_m is not None:
                console.print(
                    f"[dim]src={final_m.restore_source} matched={final_m.matched_tokens}/{final_m.total_prompt_tokens} "
                    f"TTFT={final_m.ttft_seconds:.3f}s decode={final_m.decode_tps:.1f} tok/s "
                    f"active_mem={format_bytes(final_m.active_memory_bytes)}[/dim]"
                )
    finally:
        backend.close(run_lifecycle_cleanup=True)


@cache_app.command("status")
def cmd_cache_status() -> None:
    """Show RAM/SSD usage, dynamic effective quota, hit rate, and saved prefill tokens."""
    cfg = load_config()
    cache_dir = cfg.resolved_cache_dir()
    hw = probe_hardware(cache_dir)
    store = SlabStore(cache_dir, slab_size_mb=cfg.ssd.slab_size_mb, direct_io=False)
    index = RadixIndex(cache_dir)
    try:
        disk_used = store.total_disk_bytes()
        quota = resolve_ssd_quota(cfg.ssd, disk=hw.disk, current_used_bytes=disk_used)
        kv_live, st_live = index.live_ssd_bytes()
        stats = index.get_stats()
        hits = stats.get("ram_hits", 0.0) + stats.get("ssd_hits", 0.0)
        misses = stats.get("cache_misses", 0.0)
        rate = (hits / (hits + misses) * 100.0) if (hits + misses) > 0 else 0.0

        tbl = Table(title="LocalKVFlash Cache Pool Status")
        tbl.add_column("Metric", style="cyan")
        tbl.add_column("Value", style="bold")
        tbl.add_row("Cache Directory", str(cache_dir))
        tbl.add_row("Host RAM / Pressure", f"{format_bytes(hw.total_ram_bytes)} / {hw.pressure.name}")
        tbl.add_row("SSD Quota Plan", quota.summary())
        tbl.add_row("SSD Disk Used (Slabs)", f"{format_bytes(disk_used)} ({len(store.list_slabs())} slabs)")
        tbl.add_row("Live Indexed KV / State", f"{format_bytes(kv_live)} / {format_bytes(st_live)}")
        tbl.add_row("Pinned Bytes", format_bytes(index.pinned_ssd_bytes()))
        tbl.add_row("Hit Rate (RAM+SSD)", f"{rate:.1f}% (RAM={int(stats.get('ram_hits',0))}, SSD={int(stats.get('ssd_hits',0))}, Miss={int(misses)})")
        tbl.add_row("Saved Prefill Tokens", f"{int(stats.get('saved_prefill_tokens', 0)):,}")
        console.print(tbl)
    finally:
        store.close()
        index.close()


@cache_app.command("list")
def cmd_cache_list() -> None:
    """List persisted cached sessions."""
    cfg = load_config()
    index = RadixIndex(cfg.resolved_cache_dir())
    try:
        sessions = index.list_sessions()
        if not sessions:
            console.print("[dim]No cached sessions found.[/dim]")
            return
        tbl = Table(title="Cached Sessions")
        tbl.add_column("Session ID", style="cyan")
        tbl.add_column("Tokens", justify="right")
        tbl.add_column("KV Size", justify="right")
        tbl.add_column("State Size", justify="right")
        tbl.add_column("Loc")
        tbl.add_column("Pin")
        for s in sessions:
            tbl.add_row(
                s.session_id,
                f"{s.total_tokens:,}",
                format_bytes(s.kv_bytes),
                format_bytes(s.state_bytes),
                s.location.upper(),
                "PIN" if s.pinned else "-",
            )
        console.print(tbl)
    finally:
        index.close()


@cache_app.command("pin")
def cmd_cache_pin(
    session_id: str = typer.Argument(..., help="Session ID to pin"),
    unpin: bool = typer.Option(False, "--unpin", help="Remove pin protection"),
) -> None:
    """Pin (or unpin) a session so LRU eviction will not remove it."""
    cfg = load_config()
    index = RadixIndex(cfg.resolved_cache_dir())
    try:
        ok = index.set_session_pinned(session_id, not unpin)
        if not ok:
            console.print(f"[red]Session {session_id!r} not found.[/red]")
            raise typer.Exit(code=1)
        action = "Unpinned" if unpin else "Pinned"
        console.print(f"[green]{action} session {session_id}[/green]")
    finally:
        index.close()


@cache_app.command("prune")
def cmd_cache_prune(
    compact: bool = typer.Option(False, "--compact", help="Compact fragmented slabs (>50% dead space)"),
) -> None:
    """Delete unreferenced slab files (and optionally compact fragmented slabs) to reclaim SSD space."""
    from localkvflash.core.scheduler import TieredCacheScheduler

    cfg = load_config()
    sched = TieredCacheScheduler(cfg, as_mlx=False)
    try:
        freed = sched.prune_unreferenced_slabs()
        msg = f"[green]Pruned unreferenced slabs, freed {format_bytes(freed)}.[/green]"
        if compact:
            c_cnt, c_freed = sched.compact_slabs(dead_ratio_threshold=0.50)
            msg += f"\n[green]Compacted {c_cnt} fragmented slab(s), reclaimed {format_bytes(c_freed)}.[/green]"
        console.print(msg)
    finally:
        sched.close()


@config_app.command("show")
def cmd_config_show(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Display active LocalKVFlash configuration and resolved SSD quota."""
    import json as _json

    cfg = load_config()
    hw = probe_hardware(cfg.resolved_cache_dir())
    quota = resolve_ssd_quota(cfg.ssd, disk=hw.disk)
    if json_out:
        print(
            _json.dumps(
                {
                    "config_path": str(DEFAULT_CONFIG_PATH.expanduser()),
                    "hardware": dict(cfg.hardware.__dict__),
                    "memory": dict(cfg.memory.__dict__),
                    "ssd": dict(cfg.ssd.__dict__),
                    "server": dict(cfg.server.__dict__),
                    "quota_summary": quota.summary(),
                    "effective_limit_bytes": quota.effective_limit_bytes,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    console.print(f"[dim]Config path: {DEFAULT_CONFIG_PATH.expanduser()}[/dim]")
    for sec in ("hardware", "memory", "ssd", "server"):
        console.print(f"\n[bold cyan]\\[{sec}][/bold cyan]")
        for k, v in getattr(cfg, sec).__dict__.items():
            console.print(f"  {k} = {v!r}")
    console.print(f"\n[bold green]Resolved SSD Quota:[/bold green] {quota.summary()}")


@app.command("models")
def cmd_models(
    local: bool = typer.Option(False, "--local", help="List scanned local models instead of family matrix"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Display local discovered models (--local) or Top-10 open-source model family compatibility."""
    import json as _json
    from localkvflash.core.model_compat import TOP10_MODEL_FAMILIES
    from localkvflash.core.model_registry import scan_registered_models

    if local or json_out:
        scanned = scan_registered_models()
        if json_out:
            print(
                _json.dumps(
                    {
                        **scanned,
                        "supported_families": [s.family for s in TOP10_MODEL_FAMILIES],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return
        tbl = Table(title="Local Discovered Models (MLX + GGUF)")
        tbl.add_column("Name", style="bold")
        tbl.add_column("Fmt")
        tbl.add_column("Size", justify="right")
        tbl.add_column("Paired Draft", style="green")
        tbl.add_column("Path", style="dim")
        for m in scanned.get("models", []):
            pd = m.get("paired_draft")
            tbl.add_row(
                m["name"],
                m["format"].upper(),
                format_bytes(m.get("size_bytes", 0)),
                pd["name"] if pd else "-",
                m["path"],
            )
        console.print(tbl)
        return

    tbl = Table(title="LocalKVFlash Open-Source Model Compatibility (Top-10 Families + 127+ mlx-lm Models)")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Family", style="cyan")
    tbl.add_column("Attention / State Pattern")
    tbl.add_column("Cache Codecs")
    tbl.add_column("Cold Table SSD")

    for i, spec in enumerate(TOP10_MODEL_FAMILIES, 1):
        tbl.add_row(
            str(i),
            spec.display_name,
            spec.attention_pattern,
            ", ".join(spec.expected_caches),
            "[green]Auto[/green]" if spec.supports_cold_table_offload else "[dim]N/A[/dim]",
        )
    console.print(tbl)
    console.print(
        "[dim]Tip: pass `--local` or `--json` to list your installed MLX / GGUF models.[/dim]"
    )


@app.command("disks")
def cmd_disks(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """List mounted internal/external drives and show which SSDs are eligible for caching."""
    import json as _json

    disks = list_candidate_disks()
    cfg = load_config()
    active_mp = probe_disk(cfg.resolved_cache_dir()).mount_point

    if json_out:
        print(
            _json.dumps(
                [
                    {
                        "volume_name": d.volume_name,
                        "mount_point": str(d.mount_point),
                        "location_label": d.location_label,
                        "bus_protocol": d.bus_protocol,
                        "is_ssd": d.is_ssd,
                        "is_hdd": d.is_hdd,
                        "active": d.mount_point == active_mp,
                        "free_bytes": d.free_bytes,
                        "total_bytes": d.total_bytes,
                    }
                    for d in disks
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    tbl = Table(title="Detected Storage Drives (SSD-Only Guard Enabled)")
    tbl.add_column("Volume / Mount", style="cyan")
    tbl.add_column("Type")
    tbl.add_column("Bus")
    tbl.add_column("Free / Total", justify="right")
    tbl.add_column("Status")
    tbl.add_column("Example Cache Dir")

    for d in disks:
        if d.is_hdd:
            status = "[red]BLOCKED (HDD)[/red]"
            example = "-"
        elif d.is_ssd:
            tag = " [ACTIVE]" if d.mount_point == active_mp else ""
            status = f"[green]ELIGIBLE (SSD){tag}[/green]"
            if d.is_system_volume:
                example = "~/.localkvflash/cache"
            else:
                example = str(d.mount_point / "localkvflash-cache")
        else:
            status = "[yellow]UNKNOWN MEDIA[/yellow]"
            example = str(d.mount_point / "localkvflash-cache")
        tbl.add_row(
            f"{d.volume_name or d.mount_point.name} ({d.mount_point})",
            d.location_label,
            d.bus_protocol or "-",
            f"{format_bytes(d.free_bytes)} / {format_bytes(d.total_bytes)}",
            status,
            example,
        )
    console.print(tbl)
    console.print(
        "[dim]Tip: switch SSD anytime with `lkvf config set ssd.cache_dir <path>` "
        "and `lkvf config set ssd.quota 100GB`.[/dim]"
    )


@config_app.command("set")
def cmd_config_set(
    key: str = typer.Argument(..., help="Dotted key e.g. ssd.quota, ssd.cache_dir, server.host"),
    value: str = typer.Argument(..., help="New value e.g. 200GB, auto, 0.25"),
) -> None:
    """Set a configuration value in ~/.localkvflash/config.toml."""
    cfg = load_config()
    coerced = set_config_key(cfg, key, value)
    if key == "ssd.cache_dir":
        disk = probe_disk(Path(str(coerced)))
        if disk.is_hdd and cfg.ssd.require_ssd:
            console.print(
                f"[bold red]Rejected:[/bold red] Target path {coerced!r} resides on a mechanical HDD "
                f"('{disk.volume_name or disk.mount_point}'). LocalKVFlash requires an internal or external SSD.\n"
                "Run `lkvf disks` to see eligible SSDs."
            )
            raise typer.Exit(code=1)
        console.print(
            f"[cyan]Target Drive:[/cyan] {disk.volume_name or disk.mount_point} "
            f"({disk.location_label}, bus={disk.bus_protocol or 'N/A'}, free={format_bytes(disk.free_bytes)})"
        )
    saved = save_config(cfg)
    console.print(f"[green]Updated[/green] {key} = {coerced!r} -> {saved}")
    if key.startswith("ssd."):
        quota = resolve_ssd_quota(cfg.ssd)
        console.print(f"[cyan]Resolved SSD Quota:[/cyan] {quota.summary()}")
        for w in quota.warnings:
            console.print(f"[yellow]WARN:[/yellow] {w}")


@app.command("bench")
def cmd_bench(
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Local model path or fuzzy name (omit to pick interactively)",
    ),
    quick: bool = typer.Option(True, "--quick/--full", help="--quick (~60s 4K check) or --full (32K complete bench)"),
    all_local: bool = typer.Option(False, "--all-local", help="Benchmark all auto-detected local MLX models"),
    simulate_ram: Optional[int] = typer.Option(
        None, "--simulate-ram", help="Simulate a lower RAM machine ceiling in GB (e.g. 16, 24, 32)"
    ),
    ssd_quota: str = typer.Option("64GB", "--ssd-quota", help="SSD quota used for benchmark capacity projection"),
    preset: str = typer.Option("balanced", "--preset", help="balanced | max-fidelity"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Optional Markdown report output path"),
    json_out: Optional[str] = typer.Option(None, "--json-out", help="Optional JSON output path"),
) -> None:
    """Run the LocalKVFlash Two-Screen benchmark (User Impact + Engineering Metrics)."""
    from localkvflash.bench.report import render_community_card, render_terminal_report
    from localkvflash.bench.runner import run_benchmark
    from localkvflash.core.model_discovery import discover_local_models

    mode = "quick" if quick else "full"
    targets: list[str] = []
    if all_local:
        targets = [str(m.path) for m in discover_local_models() if m.fmt == "mlx"]
        if not targets:
            console.print("[red]No local MLX models discovered.[/red]")
            raise typer.Exit(code=1)
    else:
        targets = [_select_model_interactive(model)]

    for t in targets:
        console.print(f"\n[bold cyan]Running {mode.upper()} benchmark on:[/bold cyan] {t}")
        res = run_benchmark(
            model_path=t,
            mode=mode,
            preset=preset,
            simulate_ram_gb=simulate_ram,
            ssd_quota=ssd_quota,
            output_md=output if len(targets) == 1 else None,
            output_json=json_out if len(targets) == 1 else None,
        )
        render_terminal_report(res, console)
        console.print("\n[bold dim]GitHub Community Leaderboard Row (copy-paste ready):[/bold dim]")
        console.print(render_community_card(res), markup=False)


accel_app = typer.Typer(help="Auto-detect and pull open-source speculative accelerators (DFlash2/DFlash/MTP/EAGLE-3).")
app.add_typer(accel_app, name="accel")


@accel_app.command("list")
def cmd_accel_list(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Inspect all local models and show auto-matched accelerators + recommended open-source drafts."""
    import json as _json

    from localkvflash.backends.accelerators.matcher import build_accelerator_plan
    from localkvflash.core.model_registry import scan_registered_models

    scanned = scan_registered_models()
    models = scanned.get("models") or []
    plans = [build_accelerator_plan(m["path"], local_models=models).to_dict() for m in models]

    if json_out:
        print(_json.dumps({"models": plans}, indent=2, ensure_ascii=False))
        return

    table = Table(title="LocalKVFlash Automatic Accelerator Matrix")
    table.add_column("Model", style="bold")
    table.add_column("Fmt")
    table.add_column("Auto-Selected", style="green")
    table.add_column("Draft Precision", style="magenta")
    table.add_column("Recommended Open-Source Draft (1-Click Pull)", style="cyan")
    for m, p in zip(models, plans):
        recs = p.get("recommendations") or []
        rec_str = (
            f"{recs[0]['repo_id']} ({recs[0]['expected_speedup']}, ~{recs[0]['approx_size_mb']} MB)"
            if recs
            else "—"
        )
        sel = p["selected_kind"]
        if p.get("selected_draft_name") and p["selected_kind"] in ("dflash2", "dflash", "eagle3", "standard"):
            sel = f"{sel} ({p['selected_draft_name']})"
        prec = p.get("selected_draft_precision") or "—"
        if p.get("precision_warning"):
            prec += " ⚠"
        table.add_row(m["name"], m["format"].upper(), sel, prec, rec_str)
    console.print(table)


@accel_app.command("bench")
def cmd_accel_bench(
    model: str = typer.Argument(..., help="Local MLX model path or fuzzy name to benchmark"),
    tokens: int = typer.Option(256, "--tokens", help="Max output tokens per workload"),
    save: bool = typer.Option(True, "--save/--no-save", help="Persist fastest winner to ~/.localkvflash/accel_profile.json"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Empirically benchmark vanilla vs local speculative drafts on Code + Story and save hardware winner."""
    import json as _json
    import tempfile

    from localkvflash.backends.accelerators.matcher import AccelProfileStore, build_accelerator_plan
    from localkvflash.backends.mlx_backend import MLXBackend
    from localkvflash.core.model_discovery import resolve_model_query
    from localkvflash.core.model_registry import scan_registered_models

    resolved = resolve_model_query(model) or Path(model).expanduser().resolve()
    scanned = scan_registered_models()
    plan = build_accelerator_plan(resolved, local_models=scanned.get("models") or [])

    workloads = [
        ("code", "Write a complete, clean Python LRU cache implementation with type annotations and unit tests."),
        ("story", "Write a vivid short story about a lighthouse keeper who hears an unusual radio signal in winter."),
    ]
    candidates: list[dict[str, Any]] = [{"kind": "async_eval", "name": "Vanilla (no speculation)", "path": "none", "draft_precision": "none"}]
    for cand in plan.available_local:
        k = str(cand.get("kind") or "")
        if k in ("dflash2", "dflash", "mtp", "eagle3", "standard", "prompt_lookup+async_eval"):
            candidates.append(cand)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="lkvf_accel_bench_") as tmp_dir:
        from localkvflash.backends.accelerators import (
            AsyncPipelineAccelerator,
            PromptLookupAccelerator,
        )

        cfg = load_config()
        cfg.ssd.cache_dir = tmp_dir
        cfg.ssd.lifecycle = "ephemeral"
        be = MLXBackend(config=cfg)
        be.load(str(resolved))
        try:
            for cand in candidates:
                k = str(cand.get("kind") or "")
                dpath = cand.get("path")
                if k == "async_eval":
                    be.accelerator = AsyncPipelineAccelerator()
                    be.draft_model_path = None
                elif k in ("dflash2", "dflash", "eagle3", "standard") and dpath:
                    be.attach_draft_model(dpath)
                elif k == "mtp":
                    be.attach_draft_model(None, enable_prompt_lookup=False)
                    if be.accelerator_info().get("mode") != "mtp":
                        results.append(
                            {
                                "kind": "mtp",
                                "name": cand.get("name"),
                                "path": None,
                                "draft_precision": "unavailable",
                                "mean_tps": 0.0,
                                "status": "unavailable_in_runtime",
                                "note": (
                                    "Checkpoint contains mtp.* tensors, but the loaded mlx-lm model class "
                                    "does not expose live MTP head modules."
                                ),
                                "workloads": {},
                            }
                        )
                        continue
                else:
                    be.accelerator = PromptLookupAccelerator()
                    be.draft_model_path = None
                wl_rows: dict[str, Any] = {}
                for wl_name, prompt in workloads:
                    toks = be.encode_messages([{"role": "user", "content": prompt}], add_generation_prompt=True)
                    res = be.generate(
                        session_id=f"bench_{k}_{wl_name}",
                        prompt_tokens=toks,
                        max_tokens=tokens,
                        temperature=0.0,
                        persist_after_turn=False,
                    )
                    m = res.metrics
                    wl_rows[wl_name] = {
                        "decode_tps": round(m.decode_tps, 2),
                        "tokens_per_cycle": round(m.tokens_per_cycle, 2),
                        "accept_rate": round(m.accept_rate, 3),
                        "draft_precision": m.draft_precision or cand.get("draft_precision", ""),
                        "circuit_breaks": m.circuit_breaks,
                        "stage_ms": m.stage_ms,
                    }
                mean_tps = sum(r["decode_tps"] for r in wl_rows.values()) / max(1, len(wl_rows))
                results.append(
                    {
                        "kind": k,
                        "name": cand.get("name"),
                        "path": None if dpath == "none" else dpath,
                        "draft_precision": cand.get("draft_precision", ""),
                        "mean_tps": round(mean_tps, 2),
                        "workloads": wl_rows,
                    }
                )
        finally:
            be.close(run_lifecycle_cleanup=True)

    winner = max(results, key=lambda r: r["mean_tps"]) if results else None
    if save and winner is not None and winner["kind"] != "async_eval":
        AccelProfileStore().save_winner(
            resolved,
            {
                "selected_kind": winner["kind"],
                "selected_draft_path": winner["path"],
                "draft_precision": winner["draft_precision"],
                "mean_tps": winner["mean_tps"],
                "workloads": winner["workloads"],
            },
        )

    payload = {"target": str(resolved), "winner": winner, "candidates": results}
    if json_out:
        print(_json.dumps(payload, indent=2, ensure_ascii=False))
        return

    tbl = Table(title=f"Empirical Accelerator Benchmark — {Path(resolved).name}")
    tbl.add_column("Candidate", style="bold")
    tbl.add_column("Precision", style="magenta")
    tbl.add_column("Code tok/s", justify="right")
    tbl.add_column("Story tok/s", justify="right")
    tbl.add_column("Mean tok/s", justify="right", style="green")
    tbl.add_column("tok/cycle", justify="right")
    for r in results:
        c = r["workloads"].get("code", {})
        s = r["workloads"].get("story", {})
        tbl.add_row(
            f"{r['kind']} ({r.get('name') or ''})",
            str(r.get("draft_precision") or "—"),
            f"{c.get('decode_tps', 0):.1f}",
            f"{s.get('decode_tps', 0):.1f}",
            f"{r['mean_tps']:.1f}",
            f"{c.get('tokens_per_cycle', 1.0):.2f} / {s.get('tokens_per_cycle', 1.0):.2f}",
        )
    console.print(tbl)
    if winner:
        console.print(f"[green]Winner:[/green] {winner['kind']} ({winner['mean_tps']:.1f} tok/s)" + (" — saved to accel_profile.json" if save else ""))


@accel_app.command("pull")
def cmd_accel_pull(
    repo_id: str = typer.Argument(..., help="HuggingFace repo ID (e.g. z-lab/gemma-4-26B-A4B-it-DFlash)"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Download an open-source DFlash / DFlash2 / EAGLE-3 draft model into HuggingFace cache."""
    import json as _json

    from huggingface_hub import snapshot_download

    if not json_out:
        console.print(f"[cyan]Downloading open-source accelerator:[/cyan] {repo_id} ...")
    local_dir = snapshot_download(repo_id=repo_id)
    if json_out:
        print(_json.dumps({"repo_id": repo_id, "path": local_dir, "status": "ok"}, ensure_ascii=False))
    else:
        console.print(f"[green]Ready![/green] Saved to {local_dir}")
        console.print("LocalKVFlash will now auto-pair this accelerator whenever its matching model loads.")


@accel_app.command("on")
def cmd_accel_on(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Enable the speculative acceleration engine on a running server."""
    import json as _json

    data = _api_request("POST", "/lkvf/accelerator/toggle", payload={"enabled": True}, port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        acc = (data.get("accelerator") or {}) if isinstance(data, dict) else {}
        console.print(f"[green]⚡ Acceleration Engine ON[/green] (mode={acc.get('mode', 'auto')})")


@accel_app.command("off")
def cmd_accel_off(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Disable the speculative acceleration engine (native mode) on a running server."""
    import json as _json

    data = _api_request("POST", "/lkvf/accelerator/toggle", payload={"enabled": False}, port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print("[yellow]Acceleration Engine OFF[/yellow] (native decode mode)")


@app.command("load")
def cmd_load(
    model: str = typer.Argument(..., help="Local model path or fuzzy name"),
    draft: str = typer.Option("auto", "--draft", help="Draft model path | auto | none"),
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Hot-load or switch the active model on a running LocalKVFlash server."""
    import json as _json
    from localkvflash.core.model_discovery import resolve_model_query

    resolved = resolve_model_query(model) or Path(model).expanduser()
    data = _api_request(
        "POST",
        "/lkvf/model/load",
        payload={"model_path": str(resolved), "draft_path": draft},
        port=port,
        url=url,
        timeout=180.0,
    )
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print(f"[green]Loaded:[/green] [bold]{data.get('model')}[/bold]")


@app.command("eject")
def cmd_eject(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Unload active model & draft weights to immediately return 100% RAM."""
    import json as _json

    data = _api_request("POST", "/lkvf/model/eject", port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print("[green]Model ejected.[/green] 100% model RAM returned.")


@app.command("pause")
def cmd_pause(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Pause serving (HTTP 503) and flush hot KV cache from RAM to SSD."""
    import json as _json

    data = _api_request("POST", "/lkvf/pause", port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print("[yellow]Paused.[/yellow] Hot KV flushed to SSD.")


@app.command("resume")
def cmd_resume(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Resume serving requests on a paused LocalKVFlash server."""
    import json as _json

    data = _api_request("POST", "/lkvf/resume", port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print("[green]Resumed.[/green]")


@app.command("abort")
def cmd_abort(
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Abort any active generation immediately."""
    import json as _json

    data = _api_request("POST", "/lkvf/abort", port=port, url=url)
    if json_out:
        print(_json.dumps(data, indent=2, ensure_ascii=False))
    else:
        console.print(f"Aborted: {data.get('aborted')}")


@app.command("logs")
def cmd_logs(
    clear: bool = typer.Option(False, "--clear", help="Clear all proxy runtime logs"),
    port: Optional[int] = typer.Option(None, "--port", help="Server port"),
    url: Optional[str] = typer.Option(None, "--url", help="Server base URL"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Inspect or clear live proxy runtime logs."""
    import json as _json

    if clear:
        data = _api_request("DELETE", "/lkvf/events", port=port, url=url)
        if json_out:
            print(_json.dumps(data, indent=2, ensure_ascii=False))
        else:
            console.print(f"[green]Cleared {data.get('cleared', 0)} log entries.[/green]")
        return

    events = _api_request("GET", "/lkvf/events", port=port, url=url)
    if json_out:
        print(_json.dumps(events, indent=2, ensure_ascii=False))
        return
    if not events:
        console.print("[dim]No runtime proxy logs yet.[/dim]")
        return
    for ev in events:
        console.print(
            f"[{ev['ts']}] {ev['endpoint']} {ev['source']} slot={ev['slot_id']} "
            f"matched={ev['matched_tokens']}/{ev['total_tokens']} TTFT={ev['ttft_s']}s "
            f"{ev['decode_tps']} tok/s ⚡{ev.get('accelerator', '-')}"
        )


@app.command("version")
def cmd_version(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Print LocalKVFlash version and platform info."""
    import json as _json
    import platform as _plat

    info = {
        "name": "localkvflash",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": _plat.system(),
        "machine": _plat.machine(),
    }
    if json_out:
        print(_json.dumps(info, indent=2))
    else:
        console.print(f"LocalKVFlash v{__version__} ({info['platform']} {info['machine']}, Python {info['python']})")


@app.command("doctor")
def cmd_doctor(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Run cross-platform hardware, SSD, MLX/GGUF backend & SDK health diagnostics."""
    import importlib.util
    import json as _json
    import platform as _plat

    cfg = load_config()
    hw = probe_hardware(cfg.resolved_cache_dir())
    quota = resolve_ssd_quota(cfg.ssd, disk=hw.disk)
    has_mlx = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_lm") is not None
    has_llama = importlib.util.find_spec("llama_cpp") is not None
    report = {
        "version": __version__,
        "os": _plat.system(),
        "arch": _plat.machine(),
        "python": sys.version.split()[0],
        "ram_total_bytes": hw.total_ram_bytes,
        "ssd_free_bytes": hw.disk.free_bytes,
        "ssd_is_ssd": hw.disk.is_ssd,
        "ssd_quota_summary": quota.summary(),
        "backends": {"mlx": has_mlx, "llama_cpp": has_llama},
        "recommended_backend": "mlx" if (_plat.system() == "Darwin" and _plat.machine() == "arm64") else "llama_cpp",
        "ok": has_mlx or has_llama,
    }
    if json_out:
        print(_json.dumps(report, indent=2, ensure_ascii=False))
        return
    console.print(
        Panel.fit(
            f"OS / Arch   : {report['os']} ({report['arch']}) | Python {report['python']}\n"
            f"RAM / SSD   : {format_bytes(report['ram_total_bytes'])} RAM | {format_bytes(report['ssd_free_bytes'])} SSD free\n"
            f"SSD Quota   : {report['ssd_quota_summary']}\n"
            f"MLX Backend : {'[green]installed[/green]' if has_mlx else '[dim]not installed[/dim]'}\n"
            f"GGUF Backend: {'[green]installed[/green]' if has_llama else '[dim]not installed[/dim]'}\n"
            f"Status      : {'[bold green]READY[/bold green]' if report['ok'] else '[yellow]Install mlx or llama-cpp-python[/yellow]'}",
            title=f"LocalKVFlash v{__version__} Doctor",
        )
    )


def main() -> None:
    """Unified console entry point for `lkvf`, `localkvflash`, and `lkvf-sdk`."""
    app()


if __name__ == "__main__":
    main()
