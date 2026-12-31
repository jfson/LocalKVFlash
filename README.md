<div align="center">

<img src="https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/logo.svg" alt="LocalKVFlash Logo" width="96" height="96" />

# LocalKVFlash

**Run local LLMs on your Mac/PC at up to `130+ tok/s` (rivaling commercial APIs) — expanding unified memory far beyond physical RAM.**

Run local AI without slowing down your computer. LocalKVFlash borrows spare SSD space as instant memory headroom so 16GB/24GB laptops smoothly run big open-source models while your browser, editor, and daily apps stay fast — and frees 100% of that space the moment you close it.

<p>
  <a href="https://github.com/jfson/LocalKVFlash/releases"><img src="https://img.shields.io/badge/release-v0.4.0-111111?style=flat-square" alt="Release v0.4.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-111111?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/macOS%20(MLX)%20%7C%20Windows%20%7C%20Linux-111111?style=flat-square" alt="Platforms">
  <img src="https://img.shields.io/badge/weight%20drift-0.000000-111111?style=flat-square" alt="0 Weight Drift">
  <img src="https://img.shields.io/badge/exit%20residue-0%20B-111111?style=flat-square" alt="0 B Exit">
</p>

**English** · [简体中文](README_CN.md) · [Website](https://jfson.github.io/LocalKVFlash/) · [SDK (`sdk/`)](sdk/) · [Desktop App (`app/`)](app/) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

<br/>
<a href="https://jfson.github.io/LocalKVFlash/#live-demo">
  <img src="https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/localkvflash-v040-cover-en.png" alt="LocalKVFlash 60s Live Coding Benchmark: Standard MLX OFF (39.4 tok/s) vs LocalKVFlash ON (117.4 tok/s) on Qwen4-35B-A3B" width="900" />
</a>

<sub><b>60s Live Coding Benchmark (Qwen4-35B-A3B · Apple M4 Pro 48 GB · Isolated Sequential Runs):</b> <code>2.16×</code> Overall (<code>4,861 vs 2,247 tok</code>) · <code>121.5 tok/s</code> Peak (<code>2.61×</code>) · <code>-11.67 GB</code> Physical RAM · <code>-51%</code> CPU<br/>
▶ <a href="https://jfson.github.io/LocalKVFlash/#live-demo"><b>Watch 60s Interactive Video (Official Site)</b></a> · <a href="https://jfson.github.io/LocalKVFlash/media/localkvflash-v040-coding-benchmark-en.mp4">Direct MP4 (EN)</a> · <a href="https://jfson.github.io/LocalKVFlash/media/localkvflash-v040-coding-benchmark-cn.mp4">中文版视频 (CN)</a> · <a href="https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/localkvflash-v040-coding-benchmark-en.png">60s Telemetry Chart</a></sub>

</div>

---

> **Inspiration** — Directly inspired by **MiniMax MFlashKV** ([`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV) · [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) · [Paper PDF](https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf)), bringing NVMe storage-compute KV co-design to 16–48 GB+ personal computers. Built on [Typer](https://github.com/fastapi/typer), [Rich](https://github.com/Textualize/rich), [MLX-LM](https://github.com/ml-explore/mlx-lm), and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Quick Start (1-Click for Your Agent · CLI · SDK · App)

**🤖 Easiest way — copy this one sentence to Claude Code, Cursor, Codex, or any AI Agent:**

```text
Install and start LocalKVFlash via `npx localkvflash run -d`, verify `npx localkvflash status --json`, and configure our local OpenAI base URL to `http://127.0.0.1:8100/v1` (docs: https://github.com/jfson/LocalKVFlash).
```

```bash
# Or run the zero-install CLI yourself (macOS / Windows / Linux)
npx localkvflash run -d           # Start OpenAI (:8100/v1) & Ollama (:8100) proxy
npx localkvflash status --json    # Live RAM / SSD / accelerator telemetry
npx localkvflash accel on | off   # Toggle 6-tier lossless accelerator live
```

```bash
# Python SDK & CLI
pip install "localkvflash[mlx]"        # Apple Silicon macOS
pip install "localkvflash[llama-cpp]"  # Windows / Linux (GGUF)
```

> **Qwen4 (`qwen4_moe` / `qwen4_exp`) Note:** Until upstream PyPI `mlx-lm` ships `qwen4_exp`, install `mlx-lm` from git main (and `tiktoken` / `xgrammar` if required by your Qwen4 checkpoint):
> `pip install -U git+https://github.com/ml-explore/mlx-lm.git tiktoken xgrammar`

<details>
<summary><b>3-Line Python SDK (<code>FlashKVPool</code>) &amp; TypeScript SDK (<code>LocalKVFlashClient</code>)</b></summary>

```python
from localkvflash import FlashKVPool

with FlashKVPool(ssd_quota="auto", lifecycle="ephemeral") as pool:
    match = pool.restore("sess-1", model_fp, prompt_tokens, make_cache)
    pool.persist("sess-1", model_fp, full_tokens, match.prompt_cache)
# Exit wipes temporary SSD slabs back to 0 B.
```

```ts
import { LocalKVFlashClient } from "localkvflash";

const client = new LocalKVFlashClient("http://127.0.0.1:8100");
const res = await client.chat({ messages: [{ role: "user", content: "Hello" }] });
console.log(res.choices[0].message.content, res.lkvf);
```

</details>

## Model Guide (First-Time Users: Where to Get Models?)

> **Important:** LocalKVFlash is an acceleration & unified-memory engine — it does **not** bundle multi-GB model weights. First download any open-source model via [**LM Studio**](https://lmstudio.ai/) *(easiest GUI search & download)* or [**Hugging Face (`mlx-community`)**](https://huggingface.co/mlx-community). LocalKVFlash automatically scans `~/.lmstudio/models` and `~/.cache/huggingface` on launch — zero manual path config!

**Recommended Open-Source Models by Mac RAM** *(Windows / Linux users: search the same model names with **GGUF Q4_K_M** in LM Studio or Hugging Face)*:

| Mac RAM | Recommended Primary Model (MLX) | Alternative / Coding Pick | Size | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **16 GB** | [`Qwen3-8B-4bit`](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | [`Qwen3-4B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) *(~131 tok/s)* | ~2.5–5 GB | Everyday chat & coding while Chrome/IDE stay silky smooth |
| **24 GB** | [`Qwen3-30B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit) *(MoE · 81 tok/s)* | [`gemma-4-26B-A4B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-4bit) *(Multimodal)* | ~14–17 GB | Best speed-to-intelligence ratio; SSD absorbs long-context KV |
| **32 GB** | [`Qwen3-Coder-30B-A3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) | [`Qwen3-32B-4bit`](https://huggingface.co/mlx-community/Qwen3-32B-4bit) / `Qwen4-35B-QAT` | ~17–22 GB | Flagship 30B–35B coding & reasoning with cold-table SSD offload |
| **48 GB** | [`DeepSeek-R1-Distill-Qwen-32B-4bit`](https://huggingface.co/mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit) | `Qwen4-35B-5.2bit + DFlash2` *(up to 130.5 tok/s)* | ~18–26 GB | 32B–35B flagship + 64K multi-agent pools with >20 GB free RAM |
| **48 GB+** *(64–128 GB)* | [`Llama-3.3-70B-Instruct-4bit`](https://huggingface.co/mlx-community/Llama-3.3-70B-Instruct-4bit) | 8-bit high-precision 32B / 70B+ MoE | ~40 GB+ | Full 70B+ & 8-bit fidelity with massive multi-session SSD pools |

## Core Benchmarks (Apple M4 Pro 48GB · HTTP API)

<p align="center">
  <img src="https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/hf-chart-overview.png" alt="LocalKVFlash Real-Machine Benchmark Telemetry vs LM Studio (16GB–48GB+ MLX & GGUF)" width="880" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/benchmarks-preview.png" alt="LocalKVFlash 16GB-48GB+ Unified Memory & Speed Benchmarks" width="840" />
</p>

| Pillar | Real-Machine Result |
| :--- | :--- |
| **Unified Working-Set Capacity** | **Active RAM + NVMe KV Pool**: **16 GB → `28–60 GB`** · **24 GB → `42–66 GB`** · **32 GB → `68–84 GB`** · Exit residue **`0 B`** |
| **Physical RAM Reclaimed** | **`-11.92 GiB`** real RAM freed via lossless cold sparse-table offload (`Qwen4-35B-QAT-5.2bit`: `33.90 → 21.98 GiB`, **`0.000000` drift**) |
| **Zero Impact on Daily Work** | **Run local AI without lag** — keeps system RAM in `NORMAL` state so your browser, editor & daily apps stay smooth (0 B left on close) |
| **Near-API Speed (Workload-Honest)** | **`131.8 tok/s`** MLX 4B code-edit (`+63%`, 0 VRAM) · **`130.5 tok/s`** 35B+DFlash2 code-edit (`7.67 tok/cyc`, **`88.4`** math, **`79.0`** 2K code, **`40.4`** story protected) · **`110.8 tok/s`** GGUF · **`28.9×–313.7×`** KV restore |
| **Agent-Ready & Local-Safe** | Full OpenAI `tools` / `tool_choice` / `stop` / `/v1/completions` (Claude Code, Cursor, Codex) · Loopback-only CORS & `/lkvf/*` DNS-rebinding guard ([`SECURITY.md`](SECURITY.md)) |

> **Engineering Scope Note (How Memory Expansion Actually Works):** LocalKVFlash separates **Physical RAM Reclaimed** (cold sparse embedding/PLE tables paged directly from `safetensors`, e.g., `-11.92 GiB` on 35B) from **Total Working-Set Capacity** (active unified RAM + 4 KiB direct-I/O NVMe multi-session KV/checkpoint pool). Hot dense matrix-multiply weights and the current active turn stay in unified RAM — NVMe is **never** used to swap hot dense weights per token, ensuring full compute speed without SSD thrashing.

<details>
<summary><b>Full 4-Tier Benchmark Matrix (16 GB / 24 GB / 32 GB / 48 GB · MLX &amp; GGUF vs LM Studio)</b></summary>

| Tier | Model | LM Studio | **LocalKVFlash** | Agent Share | 8K Restore | Working-Set Pool | Exit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :-: |
| **16 GB** | `Qwen3-4B` (MLX) | `76–80.6 t/s` | **`131.8 t/s`** (`+63%`) | **`40.2×`** (`0.14s`) | **`51.1×`** (`0.31s`) | **`28–60 GB`** (RAM+KV) | `0 B` |
| **16 GB** | `Qwen3-4B` (GGUF) | `~70.3 t/s` | **`110.8 t/s`** (`+58%`) | **`28.9×`** (`0.18s`) | **`36.4×`** (`0.40s`) | **`28–60 GB`** (RAM+KV) | `0 B` |
| **24 GB** | `Gemma4-26B` (MLX) | `62.9 t/s` | **`70.0 t/s`** (`+11%`) | **`30.1×`** (`0.22s`) | **`73.8×`** (`0.24s`) | **`42–66 GB`** (RAM+KV) | `0 B` |
| **24 GB** | `Qwen3-30B` (MLX) | `71–73.3 t/s` | **`81.6 t/s`** (`+11%`) | **`31.9×`** (`0.18s`) | **`33.0×`** (`0.51s`) | **`42–66 GB`** (RAM+KV) | `0 B` |
| **32 GB** | `Qwen4-35B + DFlash2` | OOM | **`130.5 t/s`** peak *(79.0 2K code)* | **`38.5×`** (`0.17s`) | **`40.2×`** (`0.44s`) | **`68–84 GB`** (`-11.92 GiB` RAM) | `0 B` |
| **48 GB** | `Qwen4-35B + DFlash2` | `40.6 t/s` | **`130.5 t/s`** peak *(88.4 math)* | **`313.7×`** (64K) | **`42.5×`** (`0.42s`) | **`96 GB`** (48 GB NVMe) | `0 B` |

</details>

## How It Works

```text
Desktop App / CLI / Agent ─▶ OpenAI (:8100/v1) & Ollama (:8100) ─▶ 6-Tier Lossless Accelerators
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
     Hot RAM Working Set     Cold Sparse Table Pager     4 KiB NVMe Slab + Radix Tree
     (Active Session KV)     (-11.92 GiB · 0.000 drift)  (F_NOCACHE · 0 B on exit)
```

- **4 KiB Direct NVMe Slab (`F_NOCACHE` / `O_DIRECT`)** — Bypasses OS page cache; up to `4.93 GiB/s` parallel KV restore with auto LRU quota (`16–48 GB`).
- **Lossless Cold Table Offload** — Streams sparse embedding/PLE rows directly from `safetensors` (`0.000000` weight drift).
- **Radix Prefix & Hybrid Checkpoints** — Cross-session Agent `System+Tools` sharing (`0.14s`) across KV, SWA, MLA, DeltaNet/SSM, and GGUF.
- **Zero-Footprint Exit (`0 B`)** — Default `ephemeral` mode unlinks all temporary slabs & WAL indices on close.

## 6-Tier Automatic Open-Source Accelerators

Auto-probed per model across **Qwen, DeepSeek, MiniMax, GLM, Gemma, Llama** (100% lossless verification, fail-safe fallback, live toggle):

| # | Accelerator | Extra RAM | Upstream |
| :-: | :--- | :---: | :--- |
| 1 | **DFlash 2 & DFlash v1** (8–16 tok block diffusion) | ~0.5–1.5 GB | [`z-lab/dflash`](https://github.com/z-lab/dflash) |
| 2 | **Native Built-in MTP** (DeepSeek / Qwen / GLM / MiniMax) | **0 GB** | [`deepseek-ai/DeepSeek-V3`](https://github.com/deepseek-ai/DeepSeek-V3) |
| 3 | **EAGLE-3** (multi-layer feature head + `d2t`) | ~0.3–0.6 GB | [`SafeAILab/EAGLE`](https://github.com/SafeAILab/EAGLE) |
| 4 | **Guarded Tiny Draft** (`draft_active ≤ 25% target`) | ~0.4–1.0 GB | [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) |
| 5 | **Adaptive 4..5-gram Prompt Lookup** (MLX + GGUF) | **0 GB** | [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding) |
| 6 | **`mx.async_eval` Async Pipeline** (Apple Silicon MLX) | **0 GB** | [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) |

## Repository Structure

- **[`sdk/`](sdk/)** — Python core engine (`localkvflash`), `lkvf` CLI, YAML model profiles, pytest suite, and npm CLI + TS SDK (`sdk/js/`).
- **[`app/`](app/)** — Native macOS Apple Silicon app (`.dmg`), minimalist Apple-style WebUI (12 languages, Light/Dark, live RAM/SSD gauges, 1-click Agent copy), Windows & Linux launchers.
- **[`site/`](site/)** — Monochrome GitHub Pages site → [jfson.github.io/LocalKVFlash](https://jfson.github.io/LocalKVFlash/).

## Releases & Downloads

| Version | Platform | Artifact | Install |
| :--- | :--- | :--- | :--- |
| **v0.4.0** | **macOS Apple Silicon** | [`LocalKVFlash-0.4.0-macos-arm64.dmg`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | Drag to `/Applications` |
| **v0.4.0** | **Windows 10 / 11** | [`LocalKVFlash-0.4.0-windows.zip`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | Run `launch_localkvflash.ps1` |
| **v0.4.0** | **Linux x64 / arm64** | [`LocalKVFlash-0.4.0-linux.tar.gz`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | Run `./install_linux.sh` |
| **v0.4.0** | **Python SDK & npm CLI** | [`localkvflash-0.4.0` (`.whl` / `.tgz`)](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | `npx localkvflash` / `pip install` |

MIT © [Jfson Sun](https://github.com/jfson)
