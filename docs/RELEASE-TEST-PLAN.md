# LocalKVFlash 发版质量验收与多架构压测规范（Release Qualification & Stress Test Plan）

> **目的**：将 **4 档位统一内存 / NVMe KV-Cache / 3 端跨平台** 评测体系、社区 M5 Max 实测暴露的 **高熵长生成 / 草稿精度塌方 / Gemma 4 思考标签泄漏 / 吞吐反转** 盲区，以及本机多架构 MoE 并发压测抓出的 **默认 Q8 缓存阻断合批 / Metal buffer 原地覆写 / SSD 冷表小批反转 / 混合缓存稀疏 `None` 槽崩溃** 等真实生产坑位彻底固化为每次发版前的标准化验收门禁。

---

## 零、历史复盘：我们是如何抓出这些真实生产盲区的？

| 盲区维度 | 早期测试范围 | 真实用户 / 多架构压测方式 | 暴露出的系统级问题（均已固化入回归用例） |
| :--- | :--- | :--- | :--- |
| **1. 任务熵分布与长度** | 短输出（128–256 tok）、代码编辑 / 事实问答为主 | **短 Prompt + 长生成（`4 × 4096` tok，thinking off）**，覆盖 **Story（高熵散文）+ Code** | 长生成下 Draft 无界 `KVCache` 线性膨胀；高熵故事段易发生投机负加速 |
| **2. 草稿权重精度** | 仅测 BF16 版 `incoai` DFlash2 | 同模对照 **BF16 DFlash2 vs 4-bit DFlash2 vs Native MTP** | 4-bit 草稿在故事/代码上从 122 崩到 75 tok/s；旧 `matcher.py` 盲目按名字排 `DFlash2 > MTP` 导致静默负加速 |
| **3. 采样温度与大词表排序税** | 以 `temperature=0.0`（Greedy）为主 | 真实对话默认 `temperature=1.0, top_p=0.95, top_k=20/64`（248K–262K 词表） | 旧 `logits_to_probs_mx` 做两次全词表 `mx.argsort`（单步 1.31 ms / 批验证 4.30 ms）；改为精确 O(V) `mx.argpartition` 后提速 **2.35–2.4×** |
| **4. 遥测口径与高速芯片基线失真** | 只看 `tok/s` + 同步 `tap_target_layers` 校准 | **GitHub Issue #1（M5 Max 128 GB + Gemma 4 26B-A4B + z-lab DFlash）** | 同步 `tap_target_layers` 把 138 tok/s 真基线压低 25–35%，导致熔断器误判净正收益；改为真双缓冲 `mx.async_eval` 校准 + `< 0.80×` 严重负收益直降 + 跨请求 `DrafterThroughputMemory` |
| **5. 跨设备内存档位（64–128 GB+）** | 仅在 48 GB 本机默认 `offload=true` + `direct_io=true` | **M5 Max 128 GB 实测** `offload=false` 与 `direct_io=false` 对照 | `offload=false` 绕过 `weight_scale` 清洗直接崩溃；128 GB 机强制 `F_NOCACHE` + Layer 1 `mx.eval` 同步税将 Vanilla 从 120 砍到 63 |
| **6. 干净 PyPI 环境 & 借用分词器** | 本机开发 venv 已预装 `mlx-lm` git main + `tiktoken` | **全新 PyPI venv** 安装 `localkvflash[mlx]` 加载 `Qwen4` / `Gemma 4` | 旧预检只特判 `qwen4_exp`，未覆盖 `gemma4` 及未来未发布架构；借用 `tiktoken.model` 漏判 `chat_template` 泄漏 `user: / assistant:` |
| **7. 多家族思考通道协议割裂** | 仅在 `/v1/chat/completions` 处理 `<think>` | 实测 **Gemma 4 (`<\|channel>thought`)**、**Muse-Glimmer (`to=self<\|message\|>...<\|eom\|>`)**、**GPT-OSS Harmony** 跨 5 大 HTTP 协议 | 思考标签直接泄漏进 `content` / `output_text`；缺少 `enable_thinking` / `chat_template_kwargs` / `thinkingConfig` 透传与 prompt 尾隐式开标签检测 |
| **8. 默认 Q8 KV 量化阻断批处理** | 玩具单测仅用 FP32 `KVCache` | **实机 Gemma-4-26B / Qwen4-35B / Muse-30B 默认配置压测**（`prefer_native_kv_quant=True`） | 默认 `QuantizedKVCache` 无 `.merge()` 导致所有真实模型默认退化串行；改为入批透明提升 `QuantizedKVCache → KVCache`、抽离后自动 `to_quantized()` 还原 |
| **9. 上游 `ArraysCache` 稀疏 `None` 槽崩溃** | 仅测全填充缓存 | **Qwen4 混合 DeltaNet + PLE `ArraysCache(4)` 批处理压测** | 上游 `mlx_lm` 的 `ArraysCache.merge` / `extract` 遇到全 `None` 槽直接抛 `StopIteration` / `TypeError`；在 `batch_scheduler.py` 补齐稀疏槽安全合并与抽离 |
| **10. 同 `session_id` Hot-RAM 并发分叉显存覆写** | 不同请求各自用独立 `session_id` | **多 Agent 共享前缀并行分叉压测（4 并发命中同一 `session_id` Hot RAM）** | MLX `KVCache.update_and_fetch` 向 256-step 缓冲原地切片赋值，浅拷贝导致同批槽位互相篡改 KV；改为 `mx.contiguous(lc.keys[..., :off, :])` 深隔离克隆 |
| **11. 稀疏 MoE + Direct-I/O 冷表小批吞吐反转** | 仅按纯 RAM 稠密/小专家模型经验设计 `C ≥ 2` 必合批 | **实机 Qwen4-35B-A3B（512 专家 + 11.92 GiB PLE `F_NOCACHE` + DFlash2）C=1 vs C=2 vs C=4 压测** | 单路 DFlash2 `79.0 tok/s`，但 C=2 批处理因 512 专家并集翻倍 + 随机 NVMe 读翻倍反跌到 `31.7 tok/s`（-60%）；引入成本感知交叉门控 `should_batch_wave`（冷表+投机小批护栏 + 通用 EMA 自校准） |
| **12. 批内落盘停顿 & 跨线程 Metal Stream 报错 & 状态竞态** | 齐步走短波测试，未在批内提前完成时落盘或立刻轮询 `/lkvf/status` | **Gemma-4-26B C=4 实机压测 + 32 并发 HTTP 压测** | 提前完成槽同步写 SSD 拖慢兄弟槽；直接用后台线程 `persist_session_async` 对未 `eval` 的 MLX 张量触发 `There is no Stream(gpu, N) in current thread.`；改为波内先入 Hot RAM、波尾在同 GPU 线程统一 `deferred_persists`，且波结束立即置 `idle` |

---

## 一、发版强制验收 6 大测试套件（Release Gate Suites）

每次发版（`v0.x.y`）前必须通过以下 **Suite A → Suite F** 全部红线；任一红线不达标禁止发版。

### Suite A：功能与数学无损单元测试（CI 自动门禁）
- **执行方式**：`pytest sdk/tests -v` + `cd sdk/js && node --test test/client.test.mjs`
- **必测项**：
  1. **架构解耦与向后兼容**：`DFlash2` / `DFlash v1` / `NativeMTP` / `Eagle3` / `PromptLookup` 全部通过统一 `SpeculativeEngine` 运行；公开 API 与 HTTP 头 100% 兼容。
  2. **Greedy 比特级无损（`temp=0.0`）**：在 `KVCache`、`QuantizedKVCache`、`RotatingKVCache`（含超过 `max_size` 环回）、Qwen4 `ArraysCache`（DeltaNet + PLE）上，全部加速器的输出 token 序列必须与原生 vanilla 自回归 **100% 逐 token 一致**。
  3. **非贪心采样正确性（`temp > 0`）**：O(V) `mx.argpartition` 采样路径与参考全排序分布误差 `< 1e-6`，零概率 token 严格屏蔽（`-1e9`），矢量化 Leviathan Rejection Sampling 无逐位同步，回滚后 cache offset 严格对齐。
  4. **草稿精度护栏（`DraftPrecisionGuard`）**：
     - 自动识别 `bf16 / fp16 / q8 / q4`；
     - 同一目标模型同时存在 `4-bit DFlash2` 与 `BF16 DFlash2` 时，必选 `BF16`；
     - 同一目标模型同时存在 `4-bit DFlash2` 与 `Native MTP` 时，**`Native MTP` 必须优先于 `4-bit DFlash2`**，且 `4-bit` 草稿附带 `precision_warning`。
  5. **吞吐感知熔断器与跨请求记忆（`SpeculationGovernor` + `DrafterThroughputMemory`）**：
     - 真双缓冲 `mx.async_eval` 校准基线（零 `tap_target_layers` 扭曲）；
     - 严重负收益（`< 0.80×`）直接跳至 `min_draft_len` 快速熔断；中度回退按比例步降；
     - 跨请求记忆键使用稳定模型+草稿指纹 `f"{model_fp}:{draft_path}"`（严禁依赖易变 `id(model)`），将冷却与深度带入下一轮。
  6. **统一内置 MTP / Drafter 发现**：单一真源覆盖 Qwen4 `mtp.*`、DeepSeek/GLM `nextn_predict_layers.*` / `eh_proj`、Gemma 4 `assistant.*` / `drafter.*`、单分片 safetensors 及活模型属性。
  7. **Draft 滑动窗约束**：当 DFlash2 配置 `sliding_window=2048` 时，Draft Cache 自动采用 `RotatingKVCache(max_size=2048)`，长生成（`>2048` tok）KV 显存不膨胀。
  8. **OpenAI Agent 协议 + 本地安全防线 + GGUF 原生模板 + 静态检查**：
     - `test_security_and_agent_api.py` 100% 通过；
     - `ruff check --select E9,F63,F7,F82,F401 sdk/src sdk/tests` 零报错；
     - `python -m build && twine check dist/*` 零报错；
     - macOS `swiftc -typecheck app/macos/LocalKVFlashApp.swift -framework AppKit -framework WebKit` 零报错。

---

### Suite B：社区级多负载投机解码实机矩阵（本机 Apple Silicon 必跑）
- **测试条件**：
  - 硬件：Apple M4 Pro 48GB（`macOS arm64`，记录精确 `mlx` / `mlx-lm` 版本）
  - 模型：`Qwen4-35B-A3B-QAT-5.2bit-MLX` + `incoai/Qwen4-35B-A3B-DFlash2`，以及 `gemma-4-26B-A4B-it-MLX-4bit` + `z-lab/gemma-4-26B-A4B-it-DFlash`
- **测试负载矩阵**：

| 用例编号 | 负载类型 | 生成长度 | 温度 | 对照模式 | 验收红线（Pass Criteria） |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **B1** | **Code（结构化代码生成）** | `512`（正式大版 `4×4096`） | `0.0` | No-Spec vs BF16 DFlash2 | BF16 DFlash2 净提速 **≥ +40%**；输出与 No-Spec **100% 逐 token 一致** |
| **B2** | **Story（高熵文学故事）** | `512`（正式大版 `4×4096`） | `0.0` | No-Spec vs BF16 DFlash2 | BF16 DFlash2 **严禁负加速**（净速度 ≥ No-Spec × 1.00，目标 ≥ +15%）；输出 **100% 一致** |
| **B3** | **Long-Gen（长序列退化检测）** | `2048–4096` | `0.0` | BF16 DFlash2 前 512 tok vs 后 512 tok | 滑动窗生效，后半段速度衰减 **< 10%**（无草稿 KV 拷贝爆炸） |
| **B4** | **Chat Sampling（默认非贪心温度）** | `256–512` | `1.0` (`top_k=20/64`) | No-Spec vs DFlash/DFlash2（Turn 1 + Turn 2） | 低接受率下熔断器必须保护 Turn 1 不雪崩，且 Turn 2 经 `DrafterThroughputMemory` 贴近 Vanilla 基线 |
| **B5** | **4-bit 劣化草稿防塌方验证** | `512`（Code + Story） | `0.0` | No-Spec vs 强制加载 4-bit DFlash2 | ① 自动匹配器拒绝将其排在 BF16/MTP 前；② 即使强制加载，`SpeculationGovernor` 触发熔断，最坏速度不低于 No-Spec 的 **90%** |
| **B6** | **零显存 Prompt Lookup 防回退** | `256`（Code-Edit + Novel Prose） | `0.0` | No-Spec vs `prompt_lookup+async_eval` | Code-Edit 显著加速（≥ +30%）；纯新写作回退 **≤ 2%** |
| **B7** | **Native MTP 对照** | `512` | `0.0` | No-Spec vs Native MTP vs BF16 DFlash2 | 并排记录三者 `tok/s`、`tok/cycle`、`accept_rate`、`draft_precision` |

- **强制落盘四元组遥测字段**：`decode_tps`、`tokens_per_cycle`、`accept_rate`、`draft_precision`、`stage_ms`、`circuit_breaks`。

---

### Suite C：4 档位统一内存扩容 & NVMe KV-Cache 核心护城河矩阵（本机必跑）
- **模拟档位**：`16 GB (12 GiB Metal)` / `24 GB (18 GiB)` / `32 GB (24 GiB)` / `48 GB (36 GiB)`
- **验收红线**：
  1. **冷表卸载零误差**：`Qwen4-35B-A3B-QAT-5.2bit` 物理常驻 `≤ 22.0 GiB`（省 `≥ 11.9 GiB`），`max_logit_diff == 0.000000`；
  2. **8K NIAH 恢复**：全线 MLX & GGUF 恢复提速 `≥ 30×`，Needle 召回 `100%`；
  3. **32K / 64K 冷重启恢复**：32K `< 350 ms`，64K `< 1.0 s`，macOS 内存压力 `NORMAL`；
  4. **Agent `System+Tools` 跨会话共享**：提速 `≥ 25×`；
  5. **多会话压力与 `F_NOCACHE`**：并发会话压力 `NORMAL`，无 OS 页缓存泄漏；
  6. **退出零残留**：`ephemeral` 模式关闭后磁盘残留严格等于 **`0 B`**（含 SQLite WAL/SHM）。

---

### Suite D：三端跨平台 CI & 发包冷启动门禁（GitHub Actions + 本地沙箱）
1. **三端矩阵 CI（`macos-latest` + `ubuntu-latest` + `windows-latest`）**：
   - Python `pytest` + `.whl/.tar.gz` 构建 + `lkvf` CLI `--json` + 实启 HTTP `/health` & WebUI + `npm test`；
   - **三端真实 GGUF 端到端测试（`test_gguf_e2e.py`）**：加载真实 `.gguf` 模型 → 4 KiB SSD 落盘 → 冷重启 SSD 恢复 → OpenAI `/v1/chat/completions` → `0 B` 退出。
2. **陌生用户冷启动沙箱验证**（发 npm 新版后必跑）：
   - 全新空 `HOME` + 最小 `PATH` 下执行 `npx -y localkvflash@<ver> doctor --json` → `run -d` → `/health` → `status --json` → `stop`，全链路零报错。

---

### Suite E：多设备内存档位、干净环境与长文本质量门禁（M5 Max 128 GB 实测清单）

| 用例编号 | 验证维度 | 测试方式 | 验收红线（Pass Criteria） |
| :--- | :--- | :--- | :--- |
| **E1** | **硬件自适应执行规划（`ExecutionPlanner`）** | 模拟 6 档设备（`16 / 24 / 32 / 48 / 64 / 128 GB+`）加载 34 GiB 含 11.92 GiB 冷表模型 | ① `16–48 GB` 默认 `offload=true` + `direct_io=true`；② `64–128 GB+` 充裕时自动纯 RAM；③ 显式 `offload=false` 清洗 `weight_scale` 零崩溃；④ 显式 `direct_io=false` 走 OS Page Cache |
| **E2** | **Layer 1 零 GPU 同步冷表查表（`ColdTableStore`）** | 对比 CPU NumPy n-gram 行号计算与原生 MLX GPU 计算 | 行号与反量化输出 **`max_logit_diff == 0.000000`**；支持任意 `(B, S)` 并发维度 |
| **E3** | **干净 PyPI 环境依赖诊断（`ModelLoader`）** | 缺少 `qwen4_exp` / `gemma4` / 未来任意 `model_type` / `tiktoken` / `xgrammar` 时调用 `diagnose_model_dependencies` | 通用查询 `mlx_lm.models` 注册表，准确给出缺失模块与一键 `pip install` 修复命令 |
| **E4** | **默认采样继承与严格分布一致（`SamplingEngine`）** | 未传采样参数时继承 `generation_config.json`，跑 4-Prompt 长文 + Leviathan 验证 | 无无故拒答/死循环，10-gram 重复率 `< 0.15`，O(V) `argpartition` 与参考分布误差 `< 1e-6` |
| **E5** | **借用分词器模板与多轮工具调用（`TokenizerAdapter`）** | `tiktoken.model` 借用模板 + 5 大协议多轮 `tool_calls` + 并发流式 SSE Keep-Alive | 绝不泄漏 `user: / assistant:`；零 `TemplateError`；0 次 `Stream(gpu, N)` 崩溃；长 Prefill 每 5s 心跳 |
| **E6** | **MTP 真实激活契约（`NativeMTPAccelerator`）** | 对无活 MTP 模块的 checkpoint 跑 `lkvf accel bench` | 诚实上报 `status: "unavailable_in_runtime"`，绝不伪造 `1.00 tok/cycle` |

---

### Suite F：多架构 MoE 并发压测、自适应双模调度与生产边缘场景门禁（新增）

> **对应自动化测试文件**：
> - `sdk/tests/test_dual_mode_batching.py`（9 项）
> - `sdk/tests/test_moe_stress_matrix.py`（10 项 CI 常驻 + 1 项 `LKVF_LIVE_STRESS=1` 实机 3 模型门禁）
> - `sdk/tests/test_systemic_compat_v034.py`（8 项）

| 用例编号 | 压测场景 | 覆盖的真实风险与测试设计 | 验收红线（Pass Criteria） |
| :--- | :--- | :--- | :--- |
| **F1** | **4 类 MoE 缓存架构并发矩阵** | 真实 MLX 稀疏路由 MoE 模型实例化 4 大架构：① 纯注意力 MoE（Qwen3/Mixtral/DeepSeek）；② SWA+全注意力 MoE（Gemma 4）；③ 混合 DeltaNet `ArraysCache(4)`（含 `None` 槽）+ 双 KV `CacheList` MoE（Qwen4）；④ NoPE/RoPE 交替 MoE（Muse-Glimmer），跑 C=4 异长流式+非流式混压 | ① 全部 4 类架构 4 路并发输出与单路贪婪 **100% 比特一致**；② 批后 Turn-2 续聊命中 Hot RAM；③ `fallback_to_serial == 0` |
| **F2** | **默认 Q8 KV 量化透明合批 & 不可合批降级** | ① `QuantizedKVCache` 并发入批 → 自动提升 `KVCache` 合并 → 抽离后自动 `to_quantized()` 还原写回 Hot RAM → Turn-2 单路继续命中 Q8 缓存；② 自定义无 `.merge` 缓存并发 | ① Q8 并发 `accelerator_mode == "continuous_batching"` 且回写后仍为 `QuantizedKVCache`；② 不可合批缓存安全走串行，`fallback_to_serial >= 1`，0 报错 |
| **F3** | **错峰异步动态入批 + 真正 SWA 滑动窗旋转** | 设 `RotatingKVCache(max_size=16)`：Slot 0 输入 24 tok（**入批前已旋转**），Slot 1 输入 6 tok（未旋转），启动解码跑过 3 步触发批旋转后，**解码中途动态插入** Slot 2（20 tok，已旋转）与 Slot 3（5 tok） | 全部 4 路（含中途 `extend_batch_prompt_cache` 动态插队槽与旋转槽）输出与单路基线 **100% 比特一致**，`peak_batch_size >= 3` |
| **F4** | **同 `session_id` Hot-RAM 并发分叉防显存覆写** | 先用 Turn-1 预热 `session_id="agent-shared"` 到 Hot RAM，再同时发射 4 条**相同 `session_id`**、不同 user 后缀的并行分支 | 4 条分支全部命中 Hot RAM (`restore_source == "ram"`)，且各自输出与独立单路基线 **100% 比特一致**（彻底验证深拷贝隔离 256-step Metal buffer） |
| **F5** | **单路 ↔ 多路抖动 + 批内混合采样 + 控制面混沌** | ① `Single → 混合采样 C=4 Batch（temp=0.0 / temp=1.0+top_k=20 / temp=1.0+top_k=64+min_p=0.05 / temp=0.7+top_p=0.9）→ Single` 连续切换；② 推理服务调用 `/lkvf/pause` → 新请求返回 `503` → `/lkvf/resume` 立刻恢复 | ① 模式切换平滑无残留；② 批内混合非贪婪采样 0 异常；③ 暂停/恢复控制面 100% 可用 |
| **F6** | **成本感知交叉门控（`should_batch_wave`）** | ① 模拟 Qwen4 + DFlash2 + Direct-I/O SSD 冷表在 `C=2 / 4 / 8` 下的门控决策；② 模拟纯 RAM 模型在线 EMA 观测到某 batch 低于单路吞吐 `0.92×` 后的自校准切换 | ① 冷表+高收益投机在 `C=2..4` 自动留在 `single_speculative`（防 `79 → 31.7 tok/s` 反转），`C=8` 放行；② EMA 发现某 `B` 倒挂后自动屏蔽该 `B` 并计入 `skipped_cost_guard` |
| **F7** | **全 5 大 HTTP 协议思考通道隔离 + 16–32 并发 ASGI 长稳** | OpenAI `/v1/chat/completions`、Codex `/v1/responses`、Claude `/v1/messages`、Gemini `/v1beta/models/*`、Ollama `/api/chat` 全测 Gemma 4 / Qwen / Harmony / Muse-Glimmer 思考块 + 隐式 prompt 开标签 + 并发混压 | ① 全 5 协议流式/非流式思考标签 **0 泄漏**；② 16–32 并发混压 **100% 通过**，压完 `queue_depth == 0`、`execution_mode == "idle"`，多波显存无增长泄漏 |
| **F8** | **实机 3 大不同架构 MoE 硬件压测门禁（`LKVF_LIVE_STRESS=1`）** | 在本机实测 `gemma-4-26B-A4B-it-MLX-4bit` + `z-lab DFlash`、`Qwen4-35B-A3B-QAT-5.2bit-MLX` + `DFlash2`、`Muse-Glimmer-1.5-30B-MLX-4bit` | 三款真实大模型加载、并发生成、思考隔离、缓存回写与门控决策全部 PASS，零 `Stream(gpu, N)` / OOM 报错 |

#### Suite F 实机压测基线参考（Apple M4 Pro 48 GB，v0.4.0 实测留档）

| 实机模型（架构） | 测试项 | 实测指标 |
| :--- | :--- | :--- |
| **`gemma-4-26B-A4B-it-MLX-4bit`** + **`z-lab DFlash`**（SWA + KV-Shared MoE，15.33 GB） | 单路贪婪（128 tok Code） | Vanilla `69.5 tok/s` → DFlash Turn 1 `75.4 tok/s` → Turn 2 `75.7 tok/s`（`4.88 tok/cyc`, `cb=0`） |
| **`gemma-4-26B-A4B-it-MLX-4bit`** | 自适应并发扩展（C=1 / 2 / 8，每路 64 tok） | `C=1 (dflash)`: `48.2 tok/s` (`15.70 GB`) → `C=2 (batch)`: `82.8 tok/s` (`15.83 GB`) → **`C=8 (batch)`: `153.5 tok/s`（3.18×，平均 TTFT `0.11s`，仅多占 `1.3 GB` 显存）** |
| **`gemma-4-26B-A4B-it-MLX-4bit`** | 错峰中途动态插队 + 混合非贪婪（`C=2→4`, `temp=0/0.7/1.0`, `top_k=20/64`） | `256 tok / 2.36s` = **`108.7 tok/s`**（`peak_batch_size=4`，0 报错） |
| **`gemma-4-26B-A4B-it-MLX-4bit`** | 批后 Turn-2 续聊 & 批内 4 路砍断 2 路 | Turn-2 `restore_source=ram`, 命中 `97/105 tok`, **TTFT `38.0 ms`**；取消隔离 100% 精准 |
| **`Qwen4-35B-A3B-QAT-5.2bit-MLX`** + **`DFlash2`**（512 专家 + DeltaNet + PLE SSD 卸载，23.60 GB） | 单路 DFlash2 vs C=2/4 批处理对比（验证成本门控必要性） | 单路 DFlash2 **`79.0 tok/s`**（`5.00 tok/cyc`）；未开成本门控时 C=2 跌至 `31.7 tok/s`、C=4 为 `42.5 tok/s`（输出 100% 比特无损但吞吐反转）→ 成本门控生效后小并发自动保持单路 DFlash2 |
| **`Muse-Glimmer-1.5-30B-MLX-4bit`**（NoPE/RoPE + SWA + Harmony，15.68 GB） | Layer 1 依赖预检 + C=2 批处理 + Harmony 通道解析 | 预检 `ok=True`，C=2 批处理正常跑通，`to=self<\|message\|>...<\|eom\|>` 通道已纳入零泄漏解析器 |
| **32 并发 × 3 波（96 请求 × 5 协议 ASGI Soak）** | 多波内存泄漏 & 队列回收 | **96/96 通过（0 报错）**，`peak_batch_size=8`，3 波显存 `2357.3 → 2358.9 → 2360.5 MB`（+1.6 MB/波，无泄漏） |
| **248K 词表 GPU 采样微基准** | `core/sampling.py` 重构前后对照 | 单步 `sample_next_token_mx`: `1.31 ms → 0.55 ms`（**2.4×**）；DFlash2 `[8, 248K]` `logits_to_probs_mx`: `4.30 ms → 1.83 ms`（**2.35×**，误差 `< 1.5e-8`） |

#### 重型长时手工专项（大版本发版前按需手动执行，不放入秒级 CI）
- **H1 — 32K–64K 超长上下文 + 多并发高压驱逐**：在 48 GB 设备上同时灌入 2–4 条 16K–32K 长上下文，迫使 macOS 触发 `WARN/CRITICAL` 内存压力，验证 `prepare_for_prefill` 驱逐、NVMe SSD 回读与 `post_turn_pressure_guard` 零 OOM / 零 swap 失控。
- **H2 — 1 小时以上长稳 Soak**：持续混合单/多路请求与随机断连，监控进程 FD 数量、SQLite WAL 文件体积、SSD Slab 配额 GC 与 Metal 峰值显存无单调上涨。

---

## 二、压测实战踩坑与排查手册（Pitfalls Playbook）

每次改动调度器、缓存层、投机解码或 HTTP 协议层后，若出现异常优先对照下表：

| 踩坑现象 | 根因定位 | 系统性解法 | 对应回归用例 |
| :--- | :--- | :--- | :--- |
| 真实模型默认配置下并发全部退化串行（`can_batch == False`） | `LFConfig.memory.prefer_native_kv_quant=True` 将 `KVCache` 封装为无 `.merge()` 的 `QuantizedKVCache` | `batch_scheduler.py` 入批前自动提升 `QuantizedKVCache → KVCache`，出批后自动 `to_quantized()` 还原 | `test_quantized_kv_cache_promotes_batches_and_requantizes` |
| Qwen4 等混合架构合并/抽离缓存报 `StopIteration` 或 `'NoneType' object is not subscriptable` | 上游 `mlx_lm` `ArraysCache.merge` / `extract` 未处理全 `None` 稀疏状态槽 | `_merge_single_layer_group` 与 `_extract_single_layer` 显式保留 `None` 槽位并递归处理 `CacheList` | `test_hybrid_arrays_cache_with_none_slot_and_rotating_kv_merge` |
| 多 Agent 并发命中同一 `session_id` Hot RAM 时输出互相串味/乱码 | MLX `KVCache.update_and_fetch` 向 256-step 预分配 buffer 原地切片赋值，浅拷贝共享同一 Metal buffer | `_clone_single_layer_cache` 对 `[:offset]` 做 `mx.contiguous` 深隔离克隆 | `test_same_session_id_concurrent_hot_ram_fork_zero_corruption` |
| 批处理提前完成槽调用 `persist_session_async` 触发 `RuntimeError: There is no Stream(gpu, N) in current thread.` | `extract_single_prompt_cache` 产出的懒求值 MLX 张量被送到后台 I/O 线程调用 `mx.eval` | 批内有兄弟槽存活时只先写 Hot RAM，把 NVMe 落盘放入 `deferred_persists` 于波尾在同一 `lkvf-gpu-engine` 线程 flush | `test_adaptive_dual_mode_bit_exact_and_radix_kv_persistence` |
| 刚收到 `[DONE]` 立刻查询 `/lkvf/status` 显示 `continuous_batching` 未归零 | 波尾仍在执行 `deferred_persists` 尚未进入 `finally` | 解码 `while slots:` 退出后立刻先置 `mode="idle", active_batch_size=0` 再 flush SSD | `test_32_concurrent_5_protocol_http_sse_soak` |
| 512 专家 + SSD 冷表卸载 + DFlash2 模型在 `C=2..4` 并发吞吐反跌 46–60% | 跨槽激活不相交专家并集 + 随机 4KiB NVMe `F_NOCACHE` 读翻倍，抵消批处理收益并损失 DFlash2 5× 摊销 | `AdaptiveBatchCoordinator.should_batch_wave` 实施冷表+高收益投机小批护栏 + 通用 EMA 交叉门控 | `test_cost_aware_batch_crossover_guard_protects_ssd_offload_speculative_moe` |
| Gemma 4 / Muse-Glimmer / GPT-OSS 思考标签漏进正文（尤其在 Codex / Claude / Gemini / Ollama 协议或模板预填开标签时） | 仅在 `/v1/chat/completions` 处理了 `<think>`，漏接其余 4 协议及 prompt 尾隐式开标签检测 | `reasoning_parser.py` 统一注册表 + `api.py` 全 5 协议接入 `ReasoningStreamSplitter`、`extract_reasoning` 与 `_detect_open_reasoning_spec` | `test_api_gemma4_reasoning_no_leak_and_thinking_kwargs_passthrough`、`test_harmony_and_muse_glimmer_reasoning_channels_no_leak` |

---

## 三、发版前标准验证命令与签核清单（Release Checklist）

### 标准一键验证命令

```bash
# 1. 全量 Python 单元 + 4 类 MoE 架构矩阵 + 并发/混沌压测（105+ 项）
PYTHONPATH=sdk/src pytest sdk/tests -v --tb=short

# 2. JS/TS SDK 回归测试
(cd sdk/js && node --test test/client.test.mjs)

# 3. 实机多架构大模型门禁（需本机有 26B/30B/35B MLX 模型权重）
LKVF_LIVE_STRESS=1 PYTHONPATH=sdk/src pytest sdk/tests/test_moe_stress_matrix.py -k test_live_local_moe_weights_stress -vv -s

# 4. 静态检查 & 打包校验
ruff check --select E9,F63,F7,F82,F401 sdk/src sdk/tests
python -m build && twine check dist/*
```

### 签核清单

- [ ] **Suite A**：全量 `pytest sdk/tests` 100% 通过（0 fail）+ JS SDK 通过 + `ruff` + `twine check` + `swiftc -typecheck`
- [ ] **Suite B**：Code / Story / Long-Gen / `temp=1.0, top_p=0.95, top_k=20/64` / 4-bit 防塌方实机对比通过，四元组遥测齐全
- [ ] **Suite C**：冷表卸载 `0.000000` 漂移、长上下文恢复、混合模型 `prefix_guard` 命中、退出 `0 B` 全部 PASS
- [ ] **Suite D**：GitHub Actions 三端 CI（含真 GGUF 端到端）全绿 + npm 陌生沙箱冷启动验证通过
- [ ] **Suite E**：多设备 `ExecutionPlanner`（16–128 GB+）+ `offload=false` 纯 RAM + `generation_config.json` 继承 + 借用 `tiktoken` 无模板泄漏 + MTP 诚实契约全部 PASS
- [ ] **Suite F**：4 类 MoE 架构矩阵 + 默认 Q8 合批还原 + 错峰动态入批 & SWA 旋转 + 同 `session_id` Hot-RAM 深隔离分叉 + 混合采样 & 暂停恢复混沌 + 成本感知交叉门控 + 全 5 协议零标签泄漏 + `LKVF_LIVE_STRESS=1` 实机多 MoE 门禁全部 PASS
- [ ] 更新版本号、`CHANGELOG.md`、中英文 README / 官网 Benchmark 数据并同步双仓
