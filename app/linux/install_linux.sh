#!/usr/bin/env bash
set -euo pipefail

# Install LocalKVFlash Linux Desktop Launcher (~/.local/bin/localkvflash-app + .desktop entry)
VENV_DIR="$HOME/.localkvflash/venv"
PY_BIN="$VENV_DIR/bin/python"
APP_BIN="$HOME/.local/bin/localkvflash-app"
DESKTOP_FILE="$HOME/.local/share/applications/localkvflash.desktop"

mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications"

if [ ! -x "$PY_BIN" ]; then
  echo "[LocalKVFlash] Creating isolated Python runtime in $VENV_DIR ..."
  CPU_WHL_IDX="https://abetlen.github.io/llama-cpp-python/whl/cpu"
  GH_WHL="https://github.com/jfson/LocalKVFlash/releases/download/v0.3.1/localkvflash-0.3.1-py3-none-any.whl"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python 3.12
    uv pip install --python "$PY_BIN" --extra-index-url "$CPU_WHL_IDX" "localkvflash[llama-cpp] @ $GH_WHL" || uv pip install --python "$PY_BIN" "$GH_WHL"
  else
    python3 -m venv "$VENV_DIR"
    "$PY_BIN" -m pip install --upgrade --prefer-binary --extra-index-url "$CPU_WHL_IDX" "localkvflash[llama-cpp] @ $GH_WHL" || "$PY_BIN" -m pip install --upgrade "$GH_WHL"
  fi
fi

cat <<'EOF' > "$APP_BIN"
#!/usr/bin/env bash
set -euo pipefail
PORT="${LKVF_PORT:-8100}"
PY_BIN="$HOME/.localkvflash/venv/bin/python"
if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  nohup "$PY_BIN" -m localkvflash.cli run --async-load --draft-model auto --host 127.0.0.1 --port "$PORT" >"$HOME/.localkvflash/desktop-app.log" 2>&1 &
  for _ in $(seq 1 40); do
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
    sleep 0.25
  done
fi
URL="http://127.0.0.1:${PORT}/"
for b in google-chrome chromium chromium-browser brave-browser microsoft-edge; do
  if command -v "$b" >/dev/null 2>&1; then
    exec "$b" --app="$URL" --window-size=1040,760
  fi
done
exec xdg-open "$URL"
EOF
chmod +x "$APP_BIN"

cat <<EOF > "$DESKTOP_FILE"
[Desktop Entry]
Type=Application
Name=LocalKVFlash
Comment=SSD-Backed Unified RAM Expansion & Local LLM Proxy
Exec=$APP_BIN
Terminal=false
Categories=Development;Utility;
EOF

echo "Installed Linux launcher: $APP_BIN"
echo "Installed desktop entry : $DESKTOP_FILE"
