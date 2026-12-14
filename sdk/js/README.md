# localkvflash

**Run local LLMs on your Mac/PC at up to `130+ tok/s` (rivaling commercial APIs) — expanding unified memory far beyond physical RAM.**

Run local AI without slowing down your computer. LocalKVFlash borrows spare SSD space as instant memory headroom so 16GB/24GB laptops smoothly run big open-source models while your browser, editor, and daily apps stay fast — and frees 100% of that space the moment you close it.

[![GitHub](https://img.shields.io/badge/GitHub-jfson%2FLocalKVFlash-111111?style=flat-square)](https://github.com/jfson/LocalKVFlash)
[![Website](https://img.shields.io/badge/Website-jfson.github.io%2FLocalKVFlash-111111?style=flat-square)](https://jfson.github.io/LocalKVFlash/)
[![License: MIT](https://img.shields.io/badge/license-MIT-111111?style=flat-square)](https://github.com/jfson/LocalKVFlash/blob/main/LICENSE)

> **Inspiration** — Directly inspired by **MiniMax MFlashKV** ([`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV) · [arXiv:2612.11484](https://arxiv.org/abs/2612.11484)), offloading cold model tables & multi-session KV memory pressure onto your NVMe SSD so Chrome, IDE & Docker stay silky smooth — and reclaiming 100% (`0 B`) the instant you quit.

## No Local Models Yet? (Where to Download)

LocalKVFlash does not bundle model weights. Download any open-source MLX (Mac) or GGUF (Windows/Linux) model via [LM Studio](https://lmstudio.ai/) or [Hugging Face (`mlx-community`)](https://huggingface.co/mlx-community) — LocalKVFlash auto-scans both on launch:

- **16 GB Mac**: `mlx-community/Qwen3-8B-4bit` or `mlx-community/Qwen3-4B-Instruct-2507-4bit`
- **24 GB Mac**: `mlx-community/Qwen3-30B-A3B-4bit` or `mlx-community/gemma-4-26B-A4B-it-4bit`
- **32 GB Mac**: `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` or `mlx-community/Qwen3-32B-4bit`
- **48 GB Mac**: `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit` or `Qwen4-35B-5.2bit + DFlash2`
- **48 GB+ Mac (64–128 GB)**: `mlx-community/Llama-3.3-70B-Instruct-4bit` or 8-bit 32B/70B+ MoE

## Core Benchmarks (Apple M4 Pro 48GB · Formal HTTP API)

![LocalKVFlash Real-Machine Benchmark Telemetry vs LM Studio](https://raw.githubusercontent.com/jfson/LocalKVFlash/main/assets/hf-chart-overview.png)

| Pillar | Real-Machine Result |
| :--- | :--- |
| **Unified Working-Set Pool** | **Active RAM + NVMe KV Pool**: **16 GB → `28–60 GB`** · **24 GB → `42–66 GB`** · **32 GB → `68–84 GB`** · Exit residue **`0 B`** |
| **Physical RAM Reclaimed** | **`-11.92 GiB`** freed via cold sparse-table offload (`Qwen4-35B-QAT-5.2bit`, **`0.000000` logit drift**) |
| **Zero Impact on Daily Work** | **Run local AI without lag** — keeps system RAM in `NORMAL` state so your browser, editor & daily apps stay smooth (0 B left on close) |
| **Near-API Speed** | **`131.8 tok/s`** MLX 4B (`+63%`, 0 VRAM) · **`130.5–137.0 tok/s`** 35B+DFlash2 (`88.4` math / `79.0` 2K code) · **`110.8 tok/s`** GGUF · **`28.9×–313.7×`** restore |
| **Agent & Local Security** | Full OpenAI `tools` / `tool_choice` / `stop` / `/v1/completions` · Loopback-only CORS & `/lkvf/*` DNS-rebinding guard |

## 1-Click: Copy One Sentence to Your AI Agent

Paste this into Claude Code, Cursor, Codex, or any coding Agent to install, start, and wire up LocalKVFlash automatically:

```text
Install and start LocalKVFlash via `npx localkvflash run -d`, verify `npx localkvflash status --json`, and configure our local OpenAI base URL to `http://127.0.0.1:8100/v1` (docs: https://github.com/jfson/LocalKVFlash).
```

## Zero-Install CLI (macOS · Windows · Linux)

Auto-bootstraps an isolated runtime in `~/.localkvflash/venv` on first run — works out of the box with MLX (Apple Silicon) and GGUF (Windows / Linux / Intel Mac):

```bash
npx localkvflash doctor --json     # Check RAM, SSD & hardware readiness
npx localkvflash run -d            # Start OpenAI (:8100/v1) & Ollama (:8100) daemon
npx localkvflash status --json     # Live RAM / SSD / accelerator telemetry
npx localkvflash accel list --json # Inspect 6-tier lossless accelerators
npx localkvflash accel on | off    # Toggle acceleration engine live
npx localkvflash models --local --json
npx localkvflash load <model> | eject | pause | resume | stop
```

## TypeScript / JavaScript SDK

```ts
import { LocalKVFlashClient } from "localkvflash";

const client = new LocalKVFlashClient("http://127.0.0.1:8100");
console.log(await client.status());

const res = await client.chat({
  messages: [{ role: "user", content: "Summarize this architecture in 3 bullets." }],
  max_tokens: 128,
});
console.log(res.choices[0].message.content, res.lkvf);
```

## Desktop App & Full Documentation

- 🌐 **Official Website**: [jfson.github.io/LocalKVFlash](https://jfson.github.io/LocalKVFlash/)
- 🖥️ **Minimalist Desktop App (macOS `.dmg` / Windows / Linux)**: [GitHub Releases](https://github.com/jfson/LocalKVFlash/releases)
- ⚙️ **Source Code & Full Benchmarks**: [github.com/jfson/LocalKVFlash](https://github.com/jfson/LocalKVFlash)

## License

MIT © [Jfson Sun](https://github.com/jfson)
