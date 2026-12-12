/**
 * Complete zero-dependency JS/TS client SDK for LocalKVFlash.
 * Works in Node.js >= 18, Bun, Deno, and browsers (CORS enabled).
 */
export class LocalKVFlashClient {
  constructor(baseUrl = "http://127.0.0.1:8100", apiKey = "") {
    this.baseUrl = String(baseUrl).replace(/\/+$/, "");
    this.apiKey = apiKey;
  }

  _headers(extra = {}) {
    const h = { "Content-Type": "application/json", ...extra };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  async _json(path, options = {}) {
    const r = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers: this._headers(options.headers || {}),
    });
    const text = await r.text();
    const data = text ? JSON.parse(text) : {};
    if (!r.ok) {
      const msg = data?.detail || data?.error || r.statusText || `HTTP ${r.status}`;
      const err = new Error(`LocalKVFlash HTTP ${r.status}: ${msg}`);
      err.status = r.status;
      err.body = data;
      throw err;
    }
    return data;
  }

  // ---- Health & Status ----
  health() {
    return this._json("/health");
  }

  ready() {
    return this._json("/ready");
  }

  status() {
    return this._json("/lkvf/status");
  }

  // ---- Models & Runtime ----
  models() {
    return this._json("/lkvf/models");
  }

  scanModels() {
    return this._json("/lkvf/models/scan", { method: "POST" });
  }

  importModel(modelPath) {
    return this._json("/lkvf/models/import", {
      method: "POST",
      body: JSON.stringify({ path: modelPath }),
    });
  }

  loadModel(modelPath, draftPath = "auto") {
    return this._json("/lkvf/model/load", {
      method: "POST",
      body: JSON.stringify({ model_path: modelPath, draft_path: draftPath }),
    });
  }

  ejectModel() {
    return this._json("/lkvf/model/eject", { method: "POST" });
  }

  pause() {
    return this._json("/lkvf/pause", { method: "POST" });
  }

  resume() {
    return this._json("/lkvf/resume", { method: "POST" });
  }

  abort() {
    return this._json("/lkvf/abort", { method: "POST" });
  }

  // ---- Accelerators ----
  accelerators() {
    return this._json("/lkvf/accelerators");
  }

  toggleAccelerator(enabled) {
    return this._json("/lkvf/accelerator/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled: Boolean(enabled) }),
    });
  }

  // ---- KV Cache Pool, Logs & Storage ----
  sessions() {
    return this._json("/lkvf/sessions");
  }

  pinSession(sessionId, pinned = true) {
    return this._json(
      `/lkvf/sessions/${encodeURIComponent(sessionId)}/pin?pinned=${Boolean(pinned)}`,
      { method: "POST" }
    );
  }

  deleteSession(sessionId) {
    return this._json(`/lkvf/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    });
  }

  pruneCache(compact = true) {
    return this._json(`/lkvf/cache/prune?compact=${Boolean(compact)}`, {
      method: "POST",
    });
  }

  events() {
    return this._json("/lkvf/events");
  }

  clearEvents() {
    return this._json("/lkvf/events", { method: "DELETE" });
  }

  disks() {
    return this._json("/lkvf/disks");
  }

  updateQuota(quota) {
    return this._json("/lkvf/config/quota", {
      method: "POST",
      body: JSON.stringify({ quota: String(quota) }),
    });
  }

  updateLifecycle(lifecycle) {
    return this._json("/lkvf/config/lifecycle", {
      method: "POST",
      body: JSON.stringify({ lifecycle }),
    });
  }

  quickBench() {
    return this._json("/lkvf/bench/quick", { method: "POST" });
  }

  // ---- OpenAI-Compatible Inference (with LKVF telemetry) ----
  async chat({
    messages,
    model = "local",
    max_tokens = 256,
    temperature = 0.0,
    top_p = 0.95,
    session_id,
  }) {
    const body = { model, messages, max_tokens, temperature, top_p, stream: false };
    if (session_id) body.session_id = session_id;
    const headers = session_id ? { "X-Session-Id": session_id } : {};
    return this._json("/v1/chat/completions", {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
  }

  async *chatStream({
    messages,
    model = "local",
    max_tokens = 256,
    temperature = 0.0,
    top_p = 0.95,
    session_id,
  }) {
    const body = { model, messages, max_tokens, temperature, top_p, stream: true };
    if (session_id) body.session_id = session_id;
    const headers = this._headers(session_id ? { "X-Session-Id": session_id } : {});
    const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
    if (!res.ok || !res.body) {
      throw new Error(`LocalKVFlash stream HTTP ${res.status}: ${await res.text()}`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        yield JSON.parse(payload);
      }
    }
  }
}

export default LocalKVFlashClient;
