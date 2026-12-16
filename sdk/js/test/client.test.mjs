import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import { LocalKVFlashClient } from "../src/index.mjs";

test("LocalKVFlashClient covers status, toggleAccelerator, clearEvents, and chat", async () => {
  let accelEnabled = true;
  let events = [{ ts: "12:00:00", source: "SSD" }];

  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : null;

    res.setHeader("Content-Type", "application/json");
    if (req.url === "/lkvf/status") {
      res.end(JSON.stringify({ version: "0.3.2", accelerator_enabled: accelEnabled }));
      return;
    }
    if (req.url === "/lkvf/accelerator/toggle" && req.method === "POST") {
      accelEnabled = Boolean(body.enabled);
      res.end(JSON.stringify({ enabled: accelEnabled, accelerator: { mode: accelEnabled ? "dflash2" : "async_eval" } }));
      return;
    }
    if (req.url === "/lkvf/events" && req.method === "GET") {
      res.end(JSON.stringify(events));
      return;
    }
    if (req.url === "/lkvf/events" && req.method === "DELETE") {
      const n = events.length;
      events = [];
      res.end(JSON.stringify({ cleared: n }));
      return;
    }
    if (req.url === "/lkvf/config" && req.method === "GET") {
      res.end(JSON.stringify({ server: { api_key: "***", api_key_set: true } }));
      return;
    }
    if (req.url === "/lkvf/config" && req.method === "POST") {
      res.end(JSON.stringify({ updated: body.values, config: { server: { api_key: "***" } } }));
      return;
    }
    if (req.url === "/lkvf/sessions/s1/messages" && req.method === "GET") {
      res.end(JSON.stringify({ session_id: "s1", messages: [{ role: "user", content: "hi" }] }));
      return;
    }
    if (req.url === "/v1/completions" && req.method === "POST") {
      res.end(JSON.stringify({ id: "cmpl-test", object: "text_completion", choices: [{ text: "42", index: 0, finish_reason: "stop" }] }));
      return;
    }
    if (req.url === "/v1/chat/completions" && req.method === "POST") {
      const hasTools = Array.isArray(body.tools) && body.tools.length > 0;
      res.end(
        JSON.stringify({
          id: "chatcmpl-test",
          object: "chat.completion",
          created: 1,
          model: body.model,
          choices: [
            {
              index: 0,
              message: hasTools
                ? {
                    role: "assistant",
                    content: null,
                    tool_calls: [
                      {
                        id: "call_1",
                        type: "function",
                        function: { name: body.tools[0].function.name, arguments: '{"city":"Tokyo"}' },
                      },
                    ],
                  }
                : { role: "assistant", content: "ok" },
              finish_reason: hasTools ? "tool_calls" : "stop",
            },
          ],
          usage: { prompt_tokens: 4, completion_tokens: 1, total_tokens: 5 },
          lkvf: {
            session_id: "s1",
            restore_source: "ssd",
            matched_tokens: 4,
            prefill_tokens: 0,
            ttft_seconds: 0.01,
            decode_tps: 99.0,
            tokens_per_cycle: 4.5,
            accept_rate: 0.88,
            draft_precision: "bf16",
          },
        })
      );
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ detail: "Not found" }));
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const client = new LocalKVFlashClient(`http://127.0.0.1:${port}`);

  try {
    const st = await client.status();
    assert.equal(st.accelerator_enabled, true);

    const off = await client.toggleAccelerator(false);
    assert.equal(off.enabled, false);

    const evs = await client.events();
    assert.equal(evs.length, 1);
    const clr = await client.clearEvents();
    assert.equal(clr.cleared, 1);
    assert.deepEqual(await client.events(), []);

    const chat = await client.chat({ messages: [{ role: "user", content: "hi" }] });
    assert.equal(chat.choices[0].message.content, "ok");
    assert.equal(chat.lkvf.restore_source, "ssd");
    assert.equal(chat.lkvf.draft_precision, "bf16");

    const toolChat = await client.chat({
      messages: [{ role: "user", content: "weather?" }],
      max_completion_tokens: 64,
      stop: ["END"],
      tools: [{ type: "function", function: { name: "get_weather", parameters: { type: "object" } } }],
      tool_choice: "auto",
    });
    assert.equal(toolChat.choices[0].finish_reason, "tool_calls");
    assert.equal(toolChat.choices[0].message.tool_calls[0].function.name, "get_weather");

    const cmpl = await client.complete({ prompt: "6 * 7 =", stop: ["\n"] });
    assert.equal(cmpl.choices[0].text, "42");

    const cfg = await client.config();
    assert.equal(cfg.server.api_key, "***");
    const patched = await client.patchConfig({ "ssd.quota": "32GB" });
    assert.equal(patched.updated["ssd.quota"], "32GB");

    const sm = await client.sessionMessages("s1");
    assert.equal(sm.messages.length, 1);
  } finally {
    server.close();
  }
});
