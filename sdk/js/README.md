# LocalKVFlash CLI & JS/TS SDK (`localkvflash`)

Cross-platform zero-install CLI launcher and TypeScript/JavaScript SDK for **LocalKVFlash** — SSD-backed unified memory expansion, millisecond long-context KV/state restore, and 6-tier lossless open-source speculative decoding (`DFlash 2 / DFlash v1 / MTP / EAGLE-3 / Adaptive N-gram / mx.async_eval`) for **macOS (Apple Silicon MLX + GGUF)**, **Windows (GGUF)**, and **Linux (GGUF)**.

## 1-Click Agent / CLI Quick Start

```bash
# Run directly without manual Python setup (auto-bootstraps ~/.localkvflash/venv)
npx localkvflash doctor --json
npx localkvflash run -d
npx localkvflash status --json
npx localkvflash accel list --json
```

### Full Remote Control (100% `--json` Ready for AI Agents)

```bash
lkvf run -d                       # Start daemon (auto-picks optimal model & accelerators)
lkvf status --json                # Live RAM / SSD / accelerator status
lkvf models --local --json        # List local MLX & GGUF models
lkvf load <model>                 # Hot-switch active model
lkvf accel on | off               # Toggle acceleration engine live
lkvf accel list --json            # Inspect matched & recommended open-source drafts
lkvf pause | resume | eject       # Instant RAM control
lkvf logs [--clear] [--json]      # Inspect or clear proxy logs
lkvf stop                         # Stop daemon (0 B exit cleanup in ephemeral mode)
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

## License

MIT
