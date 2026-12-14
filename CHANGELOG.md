# Changelog

All notable changes to **LocalKVFlash** are documented in this file.

## [0.3.1] - 2026-12-15

### Added
- **OpenAI Agent Tool Calling & Completions**:
  - Full `tools`, `tool_choice` (`none` / `auto` / `required` / forced function), `stop`, `max_completion_tokens`, `stream_options.include_usage`, and `content: null` assistant `tool_calls` message support on `POST /v1/chat/completions` (both non-streaming and SSE streaming).
  - Multi-family structured tool-call parser (`sdk/src/localkvflash/server/tool_parser.py`) covering Qwen JSON & XML `<function=...>`, Mistral `[TOOL_CALLS]`, Llama 3.1 `<|python_tag|>`, and Gemma 4 `<|call:...|>`.
  - Legacy/FIM `POST /v1/completions` endpoint for IDE autocomplete clients.
  - Updated TypeScript/JS SDK (`sdk/js`) with `tools`, `tool_choice`, `stop`, `max_completion_tokens`, `signal`, `complete()`, `config()`, `patchConfig()`, `sessionMessages()`, and v0.3.x quad-telemetry typings.
- **Local Security Hardening (`SECURITY.md`)**:
  - Replaced wildcard CORS (`allow_origins=["*"]`) with loopback-only default regex + explicit opt-in `server.cors_origins` / `LKVF_CORS_ORIGINS`.
  - Added `/lkvf/*` control-plane guard enforcing cross-origin CSRF checks, loopback `Host` header DNS-rebinding defense, and constant-time `hmac.compare_digest` Bearer auth.
  - Masked `server.api_key` in `GET/POST /lkvf/config`, blocked unsafe `ssd.cache_dir` system/home root paths, and added `X-Content-Type-Options`, `X-Frame-Options`, and `Referrer-Policy` headers.
- **CI & Documentation Rigor**:
  - Added `ruff check`, `twine check`, Python 3.11 + 3.12 matrix, and macOS `swiftc -typecheck` to GitHub Actions CI.
  - Clarified memory terminology in `README.md`, `README_CN.md`, and `site/index.html` to clearly distinguish real physical RAM reclaimed via cold sparse-table offload (`-11.92 GiB`) from total multi-session active-RAM + NVMe KV working-set capacity.

### Fixed
- **GGUF Chat Template Rendering (`llama_cpp_backend.py`)**: Replaced hardcoded ChatML (`<|im_start|>`) with sandboxed native GGUF `tokenizer.chat_template` Jinja2 rendering (with `tools` & double-BOS guard) plus architecture-aware fallbacks for Llama 3, Gemma, Mistral, DeepSeek, and ChatML.
- **macOS Desktop App Startup (`app/macos/LocalKVFlashApp.swift`)**: Fixed `~/.local/bin/lkvf` being invoked with Python `-m localkvflash.cli` flags, retained `NativeBridge` strongly, omitted CI runner paths from portable `Info.plist`, added automatic PyPI `~/.localkvflash/venv` bootstrap, and added an actionable error/retry view.
- Fixed static lint errors caught by `ruff` in `bench/runner.py` and `cli.py`.

## [0.3.0] - 2026-12-14

### Added
- **Unified `SpeculativeEngine` & `Drafter` Architecture**: Consolidated DFlash2, Native MTP, EAGLE-3, Guarded Draft, and Prompt Lookup under a shared lossless verify engine with vectorized greedy & Leviathan rejection sampling.
- **Draft Precision Guard (`<1 ms` safetensors header probe)**: Automatically detects draft quantization (BF16/FP16 vs 4-bit) to avoid quantized-draft collapse on creative/code workloads and penalizes 4-bit DFlash2 in candidate ranking.
- **Wall-Clock `SpeculationGovernor`**: Discrete non-overlapping throughput windows with hysteresis backoff prevent speculative decoding from regressing below vanilla decode speed on creative prose.
- **Quad-Telemetry & `lkvf accel bench`**: Exposes `decode_tps`, `tokens_per_cycle`, `accept_rate`, `draft_precision`, `circuit_breaks`, and `stage_ms` across HTTP headers, JSON body, CLI, and WebUI.
- **PyPI OIDC Trusted Publishing**: Automated PyPI releases (`localkvflash`) alongside npm (`localkvflash`) and GitHub Releases.

### Fixed
- Removed 16× `1/sqrt(rank)` over-damping in `DFlash2CandidateSelector` and switched to zero-sync GPU greedy walk, lifting Qwen4-35B + DFlash2 code-edit decode to `130.5 tok/s` (`7.67 tok/cyc`, `95.2%` accept) on M4 Pro 48 GB.
- Preserved `draft_cache` across governor cooldown re-anchoring to prevent repeated circuit-break cycles on long code generation.

## [0.2.1] - 2026-12-13

### Added
- Cross-platform Windows & Linux prebuilt `llama-cpp-python` GGUF E2E CI testing.
- Beginner Model Guide by Mac RAM tier (16 GB / 24 GB / 32 GB / 48 GB / 48 GB+) and 1-click Agent onboarding prompt.

## [0.2.0] - 2026-12-12

### Added
- Initial public open-source monorepo (`sdk/`, `app/`, `site/`), npm CLI (`npx localkvflash`), 4 KiB direct NVMe SlabStore (`F_NOCACHE` / `O_DIRECT`), Radix prefix tree, cold sparse-table offload, 6-tier lossless speculative accelerators, and macOS `.dmg` desktop app.
