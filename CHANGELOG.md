# Changelog

All notable changes to **LocalKVFlash** are documented in this file.

## [0.4.0] - 2026-12-31

### Added
- **Apple Silicon Adaptive Dual-Mode Scheduler (`core/batch_scheduler.py`)**:
  - Automatically switches between **Single-Stream Speculative Mode** (`C = 1`, zero batching overhead, up to 130+ tok/s) and **Continuous Batching Mode** (`C >= 2`, shared weight reads across concurrent agents with dynamic wave admission and Hot-RAM/NVMe prefix restore).
  - Transparent `QuantizedKVCache` promote-to-`KVCache` on batch entry and re-quantize on slot exit, sparse `ArraysCache` `None`-slot merge/extract guards, deep-cloned Hot-RAM fork isolation across `KVCache` / `QuantizedKVCache` / `RotatingKVCache` / `ChunkedKVCache` / `ConcatenateKVCache` / `ArraysCache` / `MambaCache` / `CacheList`, fail-closed serial fallback for unverified future cache classes, and wave-end deferred SSD persistence on the dedicated `lkvf-gpu-engine` thread.
  - **Cost-Aware Crossover Gate (`should_batch_wave`) & Online EMA Self-Calibration**: Automatically shields speculative + Direct-IO cold-table offloaded MoEs (e.g. `Qwen4-35B + DFlash2`) from small-batch throughput regressions while unlocking batch speedups on pure-RAM MoEs.
- **Universal Multi-Family Reasoning & Tool-Call Parsers (`server/reasoning_parser.py`, `server/tool_parser.py`)**:
  - Unified zero-leakage streaming & non-streaming `reasoning_content` splitting across Gemma 4 (`<|channel>thought ... <channel|>`), Qwen / DeepSeek / GLM / MiniMax (`<think>...</think>`), GPT-OSS Harmony (`<|channel|>analysis<|message|>...<|end|>`), and Muse (`to=self<|message|>...<|eom|>`), including prompt-prefilled open-tag detection and normalized `enable_thinking` / `reasoning_effort` / Anthropic `thinking` controls across all 5 HTTP APIs.
  - Added native **DeepSeek V3/R1/V3.2/V4** (`<｜tool▁calls▁begin｜>...`) and **GPT-OSS Harmony** (`to=functions.name<|message|>{...}<|call|>`) tool-call extractors alongside Qwen, Llama, Mistral, and Gemma 4.
- **Fast O(V) `mx.argpartition` GPU Sampling (`core/sampling.py`)**:
  - Replaced full O(V log V) `mx.argsort` with `mx.argpartition` top-K slicing on large vocabularies (2.35×–2.4× faster sampling on 248K-vocab models).
- **Permanent Multi-MoE & Edge-Case Stress Matrix (`sdk/tests/test_moe_stress_matrix.py`, `docs/RELEASE-TEST-PLAN.md`)**:
  - Added 29 new automated tests (110 pytest total) covering all 4 MoE cache topologies, staggered arrival, SWA rotation, same-session parallel fork aliasing, single↔batch oscillation, control-plane pause chaos, and an opt-in real-hardware 3-MoE stress gate (`LKVF_LIVE_STRESS=1`).
- **60-Second Bilingual Live Coding Benchmark Showcase (CN + EN)**:
  - Isolated sequential 60s `Qwen4-35B-A3B` coding-edit comparison videos & max-delta covers (`2.16×` overall, `121.5 tok/s` peak, `-11.67 GB` physical RAM, `-51%` CPU) integrated into `README.md`, `README_CN.md`, and the official GitHub Pages site (`#live-demo`).

### Fixed
- **Issue #1 Systemic Compatibility Fixes (Gemma 4 & Multi-Family Acceleration)**:
  - Eliminated `<|channel>thought` / `<channel|>` raw thinking marker leaks into visible `content` across OpenAI, Responses, Anthropic, Gemini, and Ollama streaming/non-streaming protocols.
  - Replaced uncalibrated speculative fallback with true `mx.async_eval` vanilla baseline calibration, severe regression circuit breaker, and per-model `DrafterThroughputMemory` so mismatched/slow drafts never degrade decode speed.
  - Unified built-in MTP / Drafter discovery and universal `mlx-lm` pre-flight dependency diagnostics.

## [0.3.3] - 2026-12-17

### Added
- **Hardware-Adaptive `ExecutionPlanner` (`core/execution_planner.py`)**:
  - Automatically plans cold-table offloading (`memory.offload_cold_tables = "auto" | true | false`) and I/O strategy (`ssd.cold_table_direct_io = "auto" | true | false`) across **16 GB / 24 GB / 32 GB / 48 GB / 64 GB / 128 GB+** unified memory tiers.
  - Selects pure RAM (`in_ram`) on 128 GB+ machines with ample headroom, OS page-cached streaming (`mmap_cached`) when free RAM comfortably exceeds the cold table size, and `F_NOCACHE` (`direct_io`) on 16–48 GB Macs to protect system responsiveness.
  - Exposed live under `/health` → `architecture.execution_plan`.
- **Universal Standalone MoE Native MTP Loader (`backends/accelerators/mtp_loader.py`)**:
  - Model-agnostic loader that structurally discovers standalone MTP weights (`mtp.*`, `model.mtp.*`, `nextn_predict_layers.*`, `model.layers.{N+k}.eh_proj.*`) discarded by upstream `mlx-lm` ports and dynamically clones the target model's own `DecoderLayer` classes with zero model-name hardcoding.
  - Supports both **Standard Single-Stream Concat MTP** (DeepSeek V3/V3.2, Qwen3-Next/3.5, GLM-4.7/5, MiMo) and **Hyper-Connection Multi-Stream MTP** (Qwen4 and future HC MoEs), achieving **1.77–2.00 tok/cycle (60–65% acceptance, +14% to +26% over vanilla)** on Qwen4-35B with zero extra download and automatic memory release when external DFlash2 drafts are attached.
- **Single-Source-of-Truth `SamplingEngine` (`core/sampling.py`)**:
  - Automatically inherits official model sampling defaults from `<model_dir>/generation_config.json` (e.g. Qwen4 `temperature=1.0, top_p=0.95, top_k=20`) when request parameters are omitted across all 5 API protocols, while honoring explicit request overrides (`temperature`, `top_p`, `top_k`, `min_p`).
  - Exact sorted-rank `top_k` / `top_p` / `min_p` filtering with strict `0.0` probability / `-1e9` log-prob masking shared identically by vanilla decode and vectorized Leviathan speculative rejection sampling.
- **Unified `ModelLoader` & `TokenizerAdapter` (`backends/model_loader.py`)**:
  - Pre-flight & runtime dependency diagnostics with exact copy-pasteable `pip install -U` fixes for experimental `mlx-lm` architectures (`qwen4_exp`), borrowed `tiktoken.model` repos, and optional runtime packages (`xgrammar`).
  - Unified chat-template discovery across `TokenizerWrapper`, inner `_tokenizer`, `chat_template.jinja`, and `tokenizer_config.json` to eliminate plain-text `user: / assistant:` fallback leaks on borrowed-`tiktoken` checkpoints.

### Fixed
- **Pure-RAM Qwen4 Loading (`offload_cold_tables = false`)**: Single-track `ngram_embedding.weight_scale` identity sanitization now runs identically for both offloaded and pure-RAM loading paths instead of crashing inside `mlx_lm`.
- **Layer 1 GPU Sync Barrier Removed (`core/cold_table_store.py`)**: Replaced per-token Metal `mx.eval(rows)` inside `_SSDNgramWrapper` with bit-exact CPU NumPy `int64` n-gram hashing.
- **Honest `accel bench` MTP Reporting (`cli.py`)**: Records `status: "unavailable_in_runtime"` when no live MTP module attaches instead of benchmarking vanilla as fake `1.00 tok/cycle` MTP.

## [0.3.2] - 2026-12-16

### Added
- **Universal Coding Agent Compatibility (5-Protocol Stack)**:
  - **OpenAI Responses API (`POST /v1/responses`)** for **Codex CLI** (`wire_api = "responses"`), supporting `instructions`, `input` items (`message` / `function_call` / `function_call_output`), flat function tools, `prompt_cache_key`, and full named SSE events (`response.created` → `response.output_text.delta` → `response.function_call_arguments.delta` → `response.completed`).
  - **Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`)** for **Claude Code**, supporting `x-api-key` authentication, `system` arrays with `cache_control` breakpoints, `tools` (`input_schema`), `tool_use` / `tool_result` blocks, named SSE streaming, and `cache_read_input_tokens` reporting.
  - **Google Gemini Native REST API (`GET /v1beta/models`, `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent?alt=sse`, `:countTokens`)** for **Gemini CLI & Google GenAI SDK**, supporting `x-goog-api-key` / `?key=` auth, `functionDeclarations` (with uppercase JSON Schema type normalization), `functionCall` / `functionResponse` multi-turn loops, and `cachedContentTokenCount`.
  - **WorkBuddy & Cursor Enhancements**: Added `GET /v1/models/{model_id}`, `developer` role normalization, `prompt_cache_key` & `X-Conversation-Id` / `X-Codex-Session-Id` routing, extra-field tolerance (`ConfigDict(extra="allow")`), initial streaming `role: "assistant"` delta, and `usage.prompt_tokens_details.cached_tokens`.
- **P0 Dedicated Single-Thread GPU Engine (`core/engine_worker.py`) & SSE Keep-Alive**:
  - Pinned all MLX/GPU lifecycle and streaming operations onto a single dedicated `lkvf-gpu-engine` OS thread bridged via `asyncio.Queue` with per-request cancellation sets and ASGI `request.is_disconnected()` abort propagation.
  - Added standard W3C SSE `: keep-alive\n\n` heartbeats every 5 seconds during long 32K–64K prefills across all 5 SSE protocols to eliminate client idle read timeouts.
- **P1 Multi-Boundary + Periodic `prefix_guard` Hybrid Checkpointing**:
  - Saves semantic boundaries (`system+tools`, static `<system-reminder>` user context, Anthropic `cache_control`, multi-turn history) plus periodic 4K-aligned `prefix_guard` checkpoints (`state_guard_interval = 4096`, preserved across turn-end GC) so hybrid SSM/DeltaNet models (Qwen4 / Gemma4) achieve ~88%+ SSD KV cache hit rates even when Agent prompts diverge mid-system or inject volatile `<current_time>` reminders.
- **P2 Proactive Memory Pressure & Long-Context Prefill Guard**:
  - Added `prepare_for_prefill()` (evicts idle hot sessions to SSD + clears Metal cache before large prefills or under `WARN`/`CRITICAL` pressure), adaptive prefill chunking (`256`), periodic Metal pool clearing every 4K tokens, and `post_turn_pressure_guard()`.

### Fixed
- **Eliminated `RuntimeError: There is no Stream(gpu, N) in current thread.`** under concurrent streaming Agent workloads + WebUI `/lkvf/status` polling.
- **Qwen4 / Jinja2 Multi-Turn `tool_calls` Rendering (`tool_parser.py`, `mlx_backend.py`, `llama_cpp_backend.py`)**: Automatically decodes OpenAI JSON-string `tool_calls[].function.arguments` into Python `dict` objects before calling `apply_chat_template()`, fixing `TemplateError: Unexpected argument types. Expected dict.` on multi-turn Agent tool loops.
- **`.ephemeral.lock` Sync**: Switching `ssd.lifecycle` via `POST /lkvf/config/lifecycle` now cleanly removes/creates `.ephemeral.lock` so persistent SSD caches survive restarts intact.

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
