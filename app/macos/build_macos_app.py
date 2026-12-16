#!/usr/bin/env python3
"""Build and install native /Applications/LocalKVFlash.app + global CLI symlinks."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SDK_DIR = ROOT / "sdk"
MACOS_DIR = Path(__file__).resolve().parent
APP_DST = Path("/Applications/LocalKVFlash.app")
VENV_PY = SDK_DIR / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = ROOT / ".venv" / "bin" / "python"
VERSION = "0.3.2"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_icns(dst_icns: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_png = td_path / "icon_1024.png"
        iconset = td_path / "AppIcon.iconset"
        iconset.mkdir()

        run(["swift", str(MACOS_DIR / "gen_icon.swift"), str(base_png)])

        sizes = [
            (16, "icon_16x16.png"),
            (32, "icon_16x16@2x.png"),
            (32, "icon_32x32.png"),
            (64, "icon_32x32@2x.png"),
            (128, "icon_128x128.png"),
            (256, "icon_128x128@2x.png"),
            (256, "icon_256x256.png"),
            (512, "icon_256x256@2x.png"),
            (512, "icon_512x512.png"),
            (1024, "icon_512x512@2x.png"),
        ]
        for px, fname in sizes:
            run(["sips", "-z", str(px), str(px), str(base_png), "--out", str(iconset / fname)])

        run(["iconutil", "-c", "icns", str(iconset), "-o", str(dst_icns)])


def build_app() -> None:
    with tempfile.TemporaryDirectory() as td:
        staging = Path(td) / "LocalKVFlash.app"
        contents = staging / "Contents"
        macos_bin_dir = contents / "MacOS"
        res_dir = contents / "Resources"
        macos_bin_dir.mkdir(parents=True)
        res_dir.mkdir(parents=True)

        # 1. Compile native arm64 AppKit + WKWebView shell
        binary = macos_bin_dir / "LocalKVFlash"
        run(
            [
                "swiftc",
                "-O",
                str(MACOS_DIR / "LocalKVFlashApp.swift"),
                "-framework",
                "AppKit",
                "-framework",
                "WebKit",
                "-o",
                str(binary),
            ]
        )

        # 2. Generate AppIcon.icns
        build_icns(res_dir / "AppIcon.icns")

        # 3. Write Info.plist (omit machine-specific venv path on portable CI builds)
        plist: dict[str, object] = {
            "CFBundleName": "LocalKVFlash",
            "CFBundleDisplayName": "LocalKVFlash",
            "CFBundleIdentifier": "com.localkvflash.app",
            "CFBundleVersion": VERSION,
            "CFBundleShortVersionString": VERSION,
            "CFBundlePackageType": "APPL",
            "CFBundleExecutable": "LocalKVFlash",
            "CFBundleIconFile": "AppIcon",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSAppTransportSecurity": {
                "NSAllowsLocalNetworking": True,
                "NSAllowsArbitraryLoads": True,
            },
        }
        if os.environ.get("CI", "").lower() != "true" and VENV_PY.exists():
            plist["LKVFPythonExecutable"] = str(VENV_PY)
        with open(contents / "Info.plist", "wb") as fh:
            plistlib.dump(plist, fh)

        # 4. Ad-hoc sign bundle for clean local macOS launch
        run(["codesign", "--force", "--deep", "--sign", "-", str(staging)])

        # 5. Install into /Applications/LocalKVFlash.app
        if APP_DST.exists():
            shutil.rmtree(APP_DST)
        shutil.copytree(staging, APP_DST, symlinks=True)
        print(f"Installed native macOS App: {APP_DST}")


def install_global_cli() -> None:
    # Refresh editable entry points (lkvf, localkvflash, lkvf-sdk)
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--python", str(VENV_PY), "-e", str(ROOT), "--no-deps"])
    else:
        run([str(VENV_PY), "-m", "pip", "install", "-e", str(ROOT), "--no-deps"])
    local_bin = Path.home() / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    for name in ("lkvf", "localkvflash", "lkvf-sdk"):
        src = VENV_PY.parent / name
        dst = local_bin / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)
        print(f"Linked CLI: {dst} -> {src}")


if __name__ == "__main__":
    install_global_cli()
    build_app()
    # Touch /Applications/LocalKVFlash.app so Finder / Spotlight refreshes icon
    os.utime(APP_DST, None)
    print("DONE!")
