# LocalKVFlash SDK & CLI (`sdk/`)

Core Python SDK, headless `--json` CLI (`lkvf` / `localkvflash`), NVMe SSD KV-cache engine (`FlashKVPool`), 6-tier lossless speculative decoding accelerators, and the cross-platform npm CLI + TypeScript client (`sdk/js/`).

👉 See the full project documentation, benchmarks, and release downloads in the [root README](../README.md) ([简体中文](../README_CN.md)).

## Python SDK & CLI

```bash
# Install from source (Apple Silicon MLX)
pip install -e ".[mlx]"

# Or cross-platform GGUF (Windows / Linux / Intel Mac)
pip install -e ".[llama-cpp]"

# Run unit tests
pytest
```

### 3-Line Python Embedding

```python
from localkvflash import FlashKVPool

with FlashKVPool(ssd_limit_gb=24) as pool:
    out = pool.chat("Qwen3-4B-MLX", "Explain 4 KiB NVMe slab paging.", session_id="demo")
```

## npm CLI & TypeScript SDK (`sdk/js/`)

```bash
cd sdk/js
npm test
npx localkvflash doctor --json
```
