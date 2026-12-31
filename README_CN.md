<div align="center">

<img src="assets/logo.svg" alt="LocalKVFlash Logo" width="96" height="96" />

# LocalKVFlash

**为你的 Mac/PC 部署本地模型提速可达 `130+ tok/s`（比肩商业 API），让可用统一内存突破物理运存上限！**

本地跑 AI，电脑不再卡顿。LocalKVFlash 借用电脑空闲固态硬盘（SSD）充当临时“扩容内存”，让 16GB / 24GB 笔记本也能流畅跑动原本装不下的大参数开源模型；跑模型的同时刷网页、办公、写代码照样丝滑，关掉软件瞬间自动清空，不占电脑一丁点空间。

<p>
  <a href="https://github.com/jfson/LocalKVFlash/releases"><img src="https://img.shields.io/badge/release-v0.4.0-111111?style=flat-square" alt="Release v0.4.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-111111?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/macOS%20(MLX)%20%7C%20Windows%20%7C%20Linux-111111?style=flat-square" alt="Platforms">
  <img src="https://img.shields.io/badge/权重误差-0.000000-111111?style=flat-square" alt="0 权重压缩">
  <img src="https://img.shields.io/badge/退出残留-0%20B-111111?style=flat-square" alt="退出 0 残留">
</p>

[English](README.md) · **简体中文** · [官网](https://jfson.github.io/LocalKVFlash/) · [SDK (`sdk/`)](sdk/) · [桌面端 (`app/`)](app/) · [安全说明](SECURITY.md) · [更新日志](CHANGELOG.md)

<br/>
<a href="https://jfson.github.io/LocalKVFlash/#live-demo">
  <img src="assets/localkvflash-v040-cover-cn.png" alt="LocalKVFlash 60秒真机编码实测对比：不开 (39.4 tok/s) vs 开启 (117.4 tok/s) · Qwen4-35B-A3B" width="900" />
</a>

<sub><b>60 秒真机 Coding 实录对比（千问 Qwen4-35B-A3B · Apple M4 Pro 48 GB · 两次独立顺序实测零抢占）：</b> 全程 <code>2.16×</code> 提速（<code>4,861 vs 2,247 tok</code>）· 峰值 <code>121.5 tok/s</code>（<code>2.61×</code>）· 物理内存直省 <code>-11.67 GB</code> · CPU 降低 <code>51%</code><br/>
▶ <a href="https://jfson.github.io/LocalKVFlash/#live-demo"><b>在官网直接观看 60s 实机对比视频</b></a> · <a href="https://jfson.github.io/LocalKVFlash/media/localkvflash-v040-coding-benchmark-cn.mp4">直链播放 (中文 MP4)</a> · <a href="https://jfson.github.io/LocalKVFlash/media/localkvflash-v040-coding-benchmark-en.mp4">English MP4</a> · <a href="assets/localkvflash-v040-coding-benchmark-cn.png">60 秒完整遥测总览图</a></sub>

</div>

---

> **灵感来源** — 核心 NVMe KV-Cache 存算协同架构直接受启发于 **MiniMax MFlashKV**（[`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV) · [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) · [论文 PDF](https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf)），将其重构落地到 16–48 GB+ 个人电脑。基于 [Typer](https://github.com/fastapi/typer)、[Rich](https://github.com/Textualize/rich)、[MLX-LM](https://github.com/ml-explore/mlx-lm) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp) 构建。

## 快速开始（一句话发给 Agent · CLI · SDK · 桌面端）

**🤖 最简单用法 —— 直接复制下面这句话发给你的 AI Agent（Cursor / Claude Code / Codex 等），让它帮你一键装好并接通：**

```text
帮我用 `npx localkvflash run -d` 安装并启动 LocalKVFlash，用 `npx localkvflash status --json` 确认状态，然后把本地模型的 OpenAI 接口地址配置为 `http://127.0.0.1:8100/v1`（项目主页：https://github.com/jfson/LocalKVFlash）。
```

```bash
# 或手动运行 NPM 零安装 CLI（macOS / Windows / Linux 自动配置隔离环境）
npx localkvflash run -d           # 启动 OpenAI (:8100/v1) & Ollama (:8100) 代理
npx localkvflash status --json    # 实时查看内存 / SSD / 加速状态
npx localkvflash accel on | off   # 实时开关 6 层无损加速引擎
```

```bash
# Python SDK & CLI
pip install "localkvflash[mlx]"        # Apple Silicon macOS
pip install "localkvflash[llama-cpp]"  # Windows / Linux (GGUF)
```

> **Qwen4 (`qwen4_moe` / `qwen4_exp`) 依赖提示：** 在 PyPI 正式版 `mlx-lm` 收录 `qwen4_exp` 之前，如需加载 Qwen4 权重，请升级 `mlx-lm` git main（部分权重按需依赖 `tiktoken` / `xgrammar`）：
> `pip install -U git+https://github.com/ml-explore/mlx-lm.git tiktoken xgrammar`

<details>
<summary><b>3 行 Python SDK（<code>FlashKVPool</code>）与 TypeScript SDK（<code>LocalKVFlashClient</code>）</b></summary>

```python
from localkvflash import FlashKVPool

with FlashKVPool(ssd_quota="auto", lifecycle="ephemeral") as pool:
    match = pool.restore("sess-1", model_fp, prompt_tokens, make_cache)
    pool.persist("sess-1", model_fp, full_tokens, match.prompt_cache)
# 退出自动清空临时 SSD 池至 0 B。
```

```ts
import { LocalKVFlashClient } from "localkvflash";

const client = new LocalKVFlashClient("http://127.0.0.1:8100");
const res = await client.chat({ messages: [{ role: "user", content: "Hello" }] });
console.log(res.choices[0].message.content, res.lkvf);
```

</details>

## 小白必看：去哪里下载模型 & 按 Mac 内存选型推荐

> **新手提示**：LocalKVFlash 是加速与统一内存扩容引擎，**安装包本身不包含几十 GB 的模型文件**。首次使用只需去 [**LM Studio**](https://lmstudio.ai/)（图形界面一键搜索下载，小白最推荐）或 [**Hugging Face（抱抱脸 `mlx-community`）**](https://huggingface.co/mlx-community) 下载任意开源模型。启动 LocalKVFlash 后会自动扫描 `~/.lmstudio/models` 与 `~/.cache/huggingface`，免手动配置路径即可开跑！

**各档位 Mac 内存推荐开源模型**（Apple Silicon 首选 **MLX**；Windows / Linux 用户在 LM Studio 或抱抱脸搜同名 **GGUF Q4_K_M** 即可）：

| Mac 内存 | 首推开源模型（MLX） | 备选 / 代码专精 | 体积约 | 体验定位 |
| :--- | :--- | :--- | :---: | :--- |
| **16 GB** | [`Qwen3-8B-4bit`](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | [`Qwen3-4B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) *(~131 tok/s)* | ~2.5–5 GB | 日常问答与代码极速流畅，同时刷网页、写代码零卡顿 |
| **24 GB** | [`Qwen3-30B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit) *(MoE · 81 tok/s)* | [`gemma-4-26B-A4B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-4bit) *(多模态)* | ~14–17 GB | 24G 甜点神选：30B 级大参数 + MoE 高速，长上下文交给 SSD |
| **32 GB** | [`Qwen3-Coder-30B-A3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) | [`Qwen3-32B-4bit`](https://huggingface.co/mlx-community/Qwen3-32B-4bit) / `Qwen4-35B-QAT` | ~17–22 GB | 借助冷表 SSD 卸载越级跑 30B–35B 旗舰代码与推理模型 |
| **48 GB** | [`DeepSeek-R1-Distill-Qwen-32B-4bit`](https://huggingface.co/mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit) | `Qwen4-35B-5.2bit + DFlash2` *(最高 130.5 tok/s)* | ~18–26 GB | 32B–35B 旗舰 + 多 Agent 64K 并发，仍留 >20 GB 空闲给工作 |
| **48 GB+** *(64–128 GB)* | [`Llama-3.3-70B-Instruct-4bit`](https://huggingface.co/mlx-community/Llama-3.3-70B-Instruct-4bit) | 8-bit 高精度 32B / 70B+ 超大 MoE | ~40 GB+ | 畅跑 70B+ 旗舰或 8-bit 满血精度，搭配超大 SSD 多会话缓存池 |

## 核心实测 Benchmark（Apple M4 Pro 48GB · 正式 HTTP 接口）

<p align="center">
  <img src="assets/hf-chart-overview.png" alt="LocalKVFlash 16GB–48GB+ 真机实测 Benchmark 对比（MLX & GGUF vs LM Studio）" width="880" />
</p>

<p align="center">
  <img src="assets/benchmarks-preview.png" alt="LocalKVFlash 16GB-48GB+ 统一内存扩容与速度实测" width="840" />
</p>

| 核心维度 | 真机实测数据 |
| :--- | :--- |
| **统一内存工作集容量** | **活跃 RAM + NVMe 多会话 KV 池**：**16 GB → `28–60 GB`** · **24 GB → `42–66 GB`** · **32 GB → `68–84 GB`** · 退出残留 **`0 B`** |
| **真实物理内存直降** | **`-11.92 GiB`** 冷表无损卸载（32 GB Mac 直接越级跑 `Qwen4-35B-QAT-5.2bit`：`33.90 → 21.98 GiB`，**`0.000000` 精度误差**） |
| **跑大模型不影响日常工作** | **电脑不再卡顿爆内存** — 系统内存保持 `NORMAL` 轻松状态，刷网页 / 办公 / 多开软件照样丝滑，关闭瞬间自动清零 |
| **比肩商业 API 速度（分场景透明）** | **`131.8 tok/s`** MLX 4B 代码编辑（`+63%`，0 显存）· **`130.5 tok/s`** 35B+DFlash2 代码编辑（`7.67 tok/cyc`，数学 **`88.4`** / 2K 长代码 **`79.0`** / 创意写作 **`40.4`** 零退化）· **`110.8 tok/s`** GGUF · **`28.9×–313.7×`** 秒级恢复 |
| **Agent 完整协议与本地安全** | 完整支持 OpenAI `tools` / `tool_choice` / `stop` / `/v1/completions`（直连 Claude Code / Cursor / Codex）· 严格回环 CORS 与 `/lkvf/*` DNS 重绑定防护（[`SECURITY.md`](SECURITY.md)） |

> **技术口径说明（严格区分真实省内存与多会话池容量）**：
> - **真实物理内存直降**：针对含超大稀疏冷表（如逐层 Embedding / PLE）的模型直接按需从 `safetensors` 直读，例如 `Qwen4-35B-QAT-5.2bit` 实测物理内存从 `33.90 GiB` 降至 `21.98 GiB`（立省 **`11.92 GiB`**，误差 `0.000000`）。
> - **统一工作集容量（RAM + NVMe KV 池）**：将非活跃长会话 KV、混合状态断点卸载至 4 KiB 直通 NVMe 池，供多 Agent / 多标签页秒级切换；**热稠密矩阵权重与当前活跃轮次仍常驻统一内存**，绝不逐 token 从 SSD 反复换入稠密权重，从而兼顾满血计算速度与日常办公流畅度。

<details>
<summary><b>展开 4 档位完整对照表（16 GB / 24 GB / 32 GB / 48 GB · MLX &amp; GGUF vs LM Studio）</b></summary>

| 档位 | 模型 | LM Studio | **LocalKVFlash** | Agent 共享 | 8K 恢复 | 工作集容量（RAM+KV池） | 退出 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :-: |
| **16 GB** | `Qwen3-4B` (MLX) | `76–80.6 t/s` | **`131.8 t/s`** (`+63%`) | **`40.2×`** (`0.14s`) | **`51.1×`** (`0.31s`) | **`28–60 GB`** (RAM+KV) | `0 B` |
| **16 GB** | `Qwen3-4B` (GGUF) | `~70.3 t/s` | **`110.8 t/s`** (`+58%`) | **`28.9×`** (`0.18s`) | **`36.4×`** (`0.40s`) | **`28–60 GB`** (RAM+KV) | `0 B` |
| **24 GB** | `Gemma4-26B` (MLX) | `62.9 t/s` | **`70.0 t/s`** (`+11%`) | **`30.1×`** (`0.22s`) | **`73.8×`** (`0.24s`) | **`42–66 GB`** (RAM+KV) | `0 B` |
| **24 GB** | `Qwen3-30B` (MLX) | `71–73.3 t/s` | **`81.6 t/s`** (`+11%`) | **`31.9×`** (`0.18s`) | **`33.0×`** (`0.51s`) | **`42–66 GB`** (RAM+KV) | `0 B` |
| **32 GB** | `Qwen4-35B + DFlash2` | OOM | **`130.5 t/s`** 峰值 *(2K长代码 79.0)* | **`38.5×`** (`0.17s`) | **`40.2×`** (`0.44s`) | **`68–84 GB`** (`-11.92 GiB` 实降) | `0 B` |
| **48 GB** | `Qwen4-35B + DFlash2` | `40.6 t/s` | **`130.5 t/s`** 峰值 *(数学 88.4)* | **`313.7×`** (64K) | **`42.5×`** (`0.42s`) | **`96 GB`** (48 GB NVMe) | `0 B` |

</details>

## 核心原理

```text
桌面端 / CLI / Agent ─▶ OpenAI (:8100/v1) & Ollama (:8100) ─▶ 6 层无损投机加速引擎
                                    │
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
      热内存工作集             超大冷表按需直读            4 KiB NVMe 池 + Radix 树
    (当前活跃会话 KV)       (省 11.92 GiB · 0 精度误差)   (F_NOCACHE · 退出 0 B 残留)
```

- **4 KiB 直通 NVMe 分页池（`F_NOCACHE` / `O_DIRECT`）** — 绕过系统页缓存防内存翻倍，并发恢复最高 `4.93 GiB/s`，内置智能 LRU 配额（`16–48 GB`）。
- **无损冷表卸载** — 按行直读 `safetensors` 巨大稀疏词表/PLE 层，绝不二次压缩权重（`0.000000` 误差）。
- **Radix 前缀树与混合状态断点** — 跨会话秒级共享 Agent `System+Tools`（`0.14s`），通吃 KV / SWA / MLA / DeltaNet / GGUF。
- **退出零残留（`0 B`）** — 默认 `ephemeral` 模式，关闭软件瞬间归还 100% 内存与 SSD 空间。

## 6 层自动开源加速器

按模型自动探测并无损叠加，全面适配 **Qwen、DeepSeek、MiniMax、GLM、Gemma、Llama**（支持顶部实时一键开关）：

| # | 加速组件 | 额外显存 | 上游开源仓库 |
| :-: | :--- | :---: | :--- |
| 1 | **DFlash 2 & DFlash v1**（8–16 token 块扩散草稿） | ~0.5–1.5 GB | [`z-lab/dflash`](https://github.com/z-lab/dflash) |
| 2 | **模型内置原生 MTP**（DeepSeek / Qwen / GLM / MiniMax） | **0 GB** | [`deepseek-ai/DeepSeek-V3`](https://github.com/deepseek-ai/DeepSeek-V3) |
| 3 | **EAGLE-3**（多层隐藏特征头 + `d2t` 映射） | ~0.3–0.6 GB | [`SafeAILab/EAGLE`](https://github.com/SafeAILab/EAGLE) |
| 4 | **受保护小草稿模型**（`draft_active ≤ 25% target`） | ~0.4–1.0 GB | [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) |
| 5 | **自适应 4..5-gram Prompt Lookup**（MLX + GGUF 全通吃） | **0 GB** | [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding) |
| 6 | **`mx.async_eval` 异步流水线**（Apple Silicon MLX） | **0 GB** | [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) |

## 目录结构

- **[`sdk/`](sdk/)** — Python 核心引擎（`localkvflash`）、`lkvf` CLI、YAML 模型配置、单测与 npm CLI / TS SDK（`sdk/js/`）。
- **[`app/`](app/)** — 原生 macOS Apple Silicon 客户端（`.dmg`）、苹果极简风控制台（12 语言、黑白主题、实时监控、一键接入 Agent）、Windows / Linux 启动器。
- **[`site/`](site/)** — 极简黑白科技风官网 → [jfson.github.io/LocalKVFlash](https://jfson.github.io/LocalKVFlash/)。

## Release 版本下载

| 版本 | 平台 | 产物 | 安装方式 |
| :--- | :--- | :--- | :--- |
| **v0.4.0** | **macOS Apple Silicon** | [`LocalKVFlash-0.4.0-macos-arm64.dmg`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | 拖入 `/Applications` |
| **v0.4.0** | **Windows 10 / 11** | [`LocalKVFlash-0.4.0-windows.zip`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | 运行 `launch_localkvflash.ps1` |
| **v0.4.0** | **Linux x64 / arm64** | [`LocalKVFlash-0.4.0-linux.tar.gz`](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | 运行 `./install_linux.sh` |
| **v0.4.0** | **Python SDK & npm CLI** | [`localkvflash-0.4.0`（`.whl` / `.tgz`）](https://github.com/jfson/LocalKVFlash/releases/tag/v0.4.0) | `npx localkvflash` / `pip install` |

MIT © [Jfson Sun](https://github.com/jfson)
