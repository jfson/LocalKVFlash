# Security Policy

## Supported Versions

Security updates are provided for the latest minor release on the `main` branch.

| Version | Supported |
| :--- | :---: |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

## Local Security Model

LocalKVFlash is designed as a **local-first inference & KV-cache runtime** bound by default to `127.0.0.1:8100`.

Built-in protections include:

1. **Loopback-Only Default Binding** — `server.host` defaults to `127.0.0.1` so the engine is not exposed to LAN/WAN unless explicitly configured.
2. **Strict CORS Allowlist** — Cross-origin browser access is restricted by default to loopback origins (`http(s)://localhost:*`, `http(s)://127.0.0.1:*`, `http(s)://[::1]:*`). Additional browser origins must be explicitly opted in via `server.cors_origins` in `config.toml` or `LKVF_CORS_ORIGINS` (comma-separated).
3. **Management Plane Protection (`/lkvf/*`)** — All control-plane endpoints (model load/eject, config updates, session deletion, disk/cache controls) enforce:
   - Origin allowlist checks & `Sec-Fetch-Site: cross-site` CSRF defense.
   - Loopback `Host` header validation when bound to loopback (DNS rebinding protection).
   - Constant-time Bearer token verification (`hmac.compare_digest`) when `server.api_key` is set.
4. **Secret Masking & Safe Path Guards** — `GET/POST /lkvf/config` masks `server.api_key` as `"***"` and never echoes secrets back. `ssd.cache_dir` rejects system root/OS/home directories (e.g. `/`, `/etc`, `/usr`, `~`, `C:\Windows`).
5. **HTTP Hardening Headers** — Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
6. **Sandboxed GGUF Template Execution** — GGUF `tokenizer.chat_template` rendering runs inside `jinja2.sandbox.ImmutableSandboxedEnvironment`.
7. **Zero-Residue Ephemeral Mode** — By default (`ssd.lifecycle = "ephemeral"`), temporary KV slabs and SQLite WAL indexes are unlinked on exit.

### Recommended Configuration for Non-Loopback / LAN Use

If you intentionally bind `--host 0.0.0.0` on a trusted private network:
- Always configure a strong `server.api_key` (via `lkvf config set server.api_key <token>`).
- Keep the port behind a firewall or private VPN (e.g. Tailscale / WireGuard).
- Only add trusted origins to `server.cors_origins` if needed by a browser UI.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use GitHub's private Security Advisory tab (`Security → Advisories → Report a vulnerability`) in this repository, or contact the maintainer directly via GitHub (`@jfson`). We aim to acknowledge reports within 72 hours and ship a fix promptly.
