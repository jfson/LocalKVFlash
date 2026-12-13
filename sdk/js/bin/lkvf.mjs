#!/usr/bin/env node
/**
 * Cross-platform zero-install CLI launcher for LocalKVFlash (macOS / Windows / Linux).
 *
 * Resolution order (strictly guards against infinite self-recursion):
 *   1. LKVF_PYTHON env var
 *   2. Isolated runtime venv: ~/.localkvflash/venv/{bin/python | Scripts/python.exe}
 *   3. Local workspace .venv/{bin/python | Scripts/python.exe}
 *   4. System Python (python3 / python) with `localkvflash` importable
 *   5. Non-self `lkvf` binary found on PATH
 *   6. Auto-bootstrap into ~/.localkvflash/venv (uv or python venv + pip)
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const IS_WIN = process.platform === "win32";
const IS_MAC_ARM64 = process.platform === "darwin" && process.arch === "arm64";
const SELF_FILE = fs.realpathSync(fileURLToPath(import.meta.url));
const PKG_JSON = JSON.parse(
  fs.readFileSync(path.resolve(path.dirname(SELF_FILE), "../package.json"), "utf8")
);

const args = process.argv.slice(2);

if (args.length === 1 && (args[0] === "--npm-version" || args[0] === "-V")) {
  console.log(`${PKG_JSON.name} v${PKG_JSON.version} (node ${process.version}, ${process.platform}/${process.arch})`);
  process.exit(0);
}

function venvPython(venvDir) {
  return IS_WIN
    ? path.join(venvDir, "Scripts", "python.exe")
    : path.join(venvDir, "bin", "python");
}

function canImportLocalKVFlash(pyExe) {
  if (!pyExe || !fs.existsSync(pyExe)) return false;
  const check = spawnSync(pyExe, ["-c", "import localkvflash"], { stdio: "ignore" });
  return check.status === 0;
}

function commandExists(cmd) {
  const probe = spawnSync(cmd, ["--version"], { stdio: "ignore" });
  return !probe.error && probe.status === 0;
}

function findNonSelfPathBinary(name) {
  const pathEnv = process.env.PATH || "";
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  const exts = IS_WIN ? [".exe", ".cmd", ".bat", ""] : [""];
  for (const d of dirs) {
    for (const ext of exts) {
      const full = path.join(d, name + ext);
      if (!fs.existsSync(full)) continue;
      try {
        const real = fs.realpathSync(full);
        if (real === SELF_FILE) continue; // Prevent recursive self-call!
        // Also avoid invoking another JS wrapper pointing to lkvf.mjs
        if (real.endsWith("lkvf.mjs")) continue;
        return full;
      } catch {
        continue;
      }
    }
  }
  return null;
}

function runAndExit(cmd, cmdArgs) {
  const res = spawnSync(cmd, cmdArgs, { stdio: "inherit" });
  if (res.error) {
    console.error(`[localkvflash] Failed to run ${cmd}: ${res.error.message}`);
    process.exit(1);
  }
  process.exit(res.status ?? 0);
}

function resolveExistingRuntime() {
  // 1. Explicit env override
  if (process.env.LKVF_PYTHON && canImportLocalKVFlash(process.env.LKVF_PYTHON)) {
    return { cmd: process.env.LKVF_PYTHON, prefix: ["-m", "localkvflash.cli"] };
  }

  // 2. Managed isolated runtime (~/.localkvflash/venv)
  const homeVenvPy = venvPython(path.join(os.homedir(), ".localkvflash", "venv"));
  if (canImportLocalKVFlash(homeVenvPy)) {
    return { cmd: homeVenvPy, prefix: ["-m", "localkvflash.cli"] };
  }

  // 3. Monorepo / local project .venv (walking up from cwd and package dir)
  const searchRoots = [process.cwd(), path.resolve(path.dirname(SELF_FILE), "../../..")];
  for (const root of searchRoots) {
    const localPy = venvPython(path.join(root, ".venv"));
    if (canImportLocalKVFlash(localPy)) {
      return { cmd: localPy, prefix: ["-m", "localkvflash.cli"] };
    }
  }

  // 4. Non-self `lkvf` Python console script on PATH
  const pathBin = findNonSelfPathBinary("lkvf");
  if (pathBin) {
    return { cmd: pathBin, prefix: [] };
  }

  // 5. System python3 / python
  for (const py of IS_WIN ? ["python", "python3", "py"] : ["python3", "python"]) {
    const chk = spawnSync(py, ["-c", "import localkvflash"], { stdio: "ignore" });
    if (!chk.error && chk.status === 0) {
      return { cmd: py, prefix: ["-m", "localkvflash.cli"] };
    }
  }

  return null;
}

function bootstrapManagedVenv() {
  const venvDir = path.join(os.homedir(), ".localkvflash", "venv");
  const extra = IS_MAC_ARM64 ? "mlx" : "llama-cpp";
  const ver = PKG_JSON.version;
  const ghWheel = `https://github.com/jfson/LocalKVFlash/releases/download/v${ver}/localkvflash-${ver}-py3-none-any.whl`;
  const candidates = process.env.LKVF_PIP_SPEC
    ? [process.env.LKVF_PIP_SPEC]
    : [
        `localkvflash[${extra}]`,
        `localkvflash[${extra}] @ ${ghWheel}`,
        ghWheel,
        "localkvflash",
      ];

  console.error(
    `[localkvflash] First-time setup on ${process.platform}/${process.arch}: installing runtime into ${venvDir} ...`
  );
  fs.mkdirSync(path.dirname(venvDir), { recursive: true });

  const installWith = (installerArgsFn, py) => {
    for (const spec of candidates) {
      const [exe, cmdArgs] = installerArgsFn(spec);
      const ins = spawnSync(exe, cmdArgs, { stdio: "inherit" });
      if (ins.status === 0 && canImportLocalKVFlash(py)) {
        return true;
      }
    }
    return false;
  };

  const extraIndex = IS_MAC_ARM64 ? [] : ["--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cpu"];

  if (commandExists("uv")) {
    const mk = spawnSync("uv", ["venv", venvDir, "--python", "3.12"], { stdio: "inherit" });
    if (mk.status === 0) {
      const py = venvPython(venvDir);
      if (installWith((spec) => ["uv", ["pip", "install", "--python", py, ...extraIndex, spec]], py)) {
        return { cmd: py, prefix: ["-m", "localkvflash.cli"] };
      }
    }
  }

  // Fallback to standard python -m venv + pip
  for (const pyCmd of IS_WIN ? ["python", "python3"] : ["python3", "python"]) {
    if (!commandExists(pyCmd)) continue;
    const mk = spawnSync(pyCmd, ["-m", "venv", venvDir], { stdio: "inherit" });
    if (mk.status === 0) {
      const py = venvPython(venvDir);
      const pipExtra = IS_MAC_ARM64 ? [] : ["--prefer-binary", ...extraIndex];
      if (installWith((spec) => [py, ["-m", "pip", "install", "--upgrade", ...pipExtra, spec]], py)) {
        return { cmd: py, prefix: ["-m", "localkvflash.cli"] };
      }
    }
  }

  return null;
}

let runtime = resolveExistingRuntime();
if (!runtime && process.env.LKVF_NO_BOOTSTRAP !== "1") {
  runtime = bootstrapManagedVenv();
}

if (runtime) {
  runAndExit(runtime.cmd, [...runtime.prefix, ...args]);
}

console.error(
  [
    "LocalKVFlash Python runtime not found and automatic bootstrap could not complete.",
    "Install manually with:",
    IS_MAC_ARM64
      ? "  pip install 'localkvflash[mlx]'        # Apple Silicon macOS"
      : "  pip install 'localkvflash[llama-cpp]'  # Windows / Linux (GGUF)",
    "Or set LKVF_PYTHON=/path/to/python",
  ].join("\n")
);
process.exit(1);
