#!/usr/bin/env bash
set -euo pipefail

# Build a drag-to-Applications Apple Silicon macOS DMG for LocalKVFlash.app
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
APP_PATH="${1:-/Applications/LocalKVFlash.app}"
OUT_DMG="${2:-$ROOT_DIR/dist/LocalKVFlash-0.2.0-arm64.dmg}"

if [ ! -d "$APP_PATH" ]; then
  echo "Building LocalKVFlash.app first..."
  PYTHON_BIN="${ROOT_DIR}/sdk/.venv/bin/python"
  [ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"
  "$PYTHON_BIN" "$ROOT_DIR/app/macos/build_macos_app.py"
fi

mkdir -p "$(dirname "$OUT_DMG")"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp -R "$APP_PATH" "$STAGE/LocalKVFlash.app"
ln -s /Applications "$STAGE/Applications"

rm -f "$OUT_DMG"
hdiutil create -volname "LocalKVFlash" -srcfolder "$STAGE" -ov -format UDZO "$OUT_DMG"
echo "Created macOS DMG: $OUT_DMG"
