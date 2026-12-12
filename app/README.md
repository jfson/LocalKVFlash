# LocalKVFlash Desktop App (`app/`)

Minimalist Apple-style desktop console for **LocalKVFlash**, powered by the core SDK in [`../sdk`](../sdk):

- **`webui/index.html`** — Single-file Apple-inspired interface with live RAM/SSD telemetry, 1%-step SSD quota slider, live `⚡ Accel Engine` switch, 1-click Agent setup, 12 offline languages, and Light/Dark mode.
- **`macos/`** — Native Apple Silicon Swift (`AppKit` + `WKWebView`) bundle builder (`build_macos_app.py`), Leaping Koi `.icns` icon generator (`gen_icon.swift`), and drag-to-Applications `.dmg` packager (`build_dmg.sh`).
- **`windows/`** — Windows 10/11 PowerShell desktop launcher (`launch_localkvflash.ps1`).
- **`linux/`** — Linux x64/arm64 desktop installer & launcher (`install_linux.sh`).
- **`homebrew/`** — Homebrew Formula (`localkvflash.rb`).

👉 See the full project documentation, benchmarks, and prebuilt binaries in the [root README](../README.md) ([简体中文](../README_CN.md)).

## Build macOS App Locally (Apple Silicon)

```bash
python3 app/macos/build_macos_app.py
bash app/macos/build_dmg.sh
```
