#!/usr/bin/env python3
"""Native macOS WKWebView desktop launcher for Helix • Luma (ClinSwarm Studio v0.1).

Runs FastAPI + Uvicorn in-process on a background thread and opens a pure native
macOS WKWebView window (via pywebview) so the menu bar shows "Helix • Luma"
instead of Chrome, and closing the window cleanly shuts down the backend.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402


def _wait_for_server(url: str, timeout_sec: float = 12.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/settings", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _start_uvicorn_thread(host: str, port: int) -> uvicorn.Server:
    config = uvicorn.Config("studio_app:app", host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    # Disable signal handler registration inside non-main thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return server


def _configure_macos_branding() -> None:
    """Set macOS menu bar title and Dock icon to Helix • Luma when using AppKit."""
    try:
        from Foundation import NSBundle  # type: ignore

        bundle = NSBundle.mainBundle()
        if bundle is not None:
            info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
            if info is not None:
                info["CFBundleName"] = "Helix • Luma"
    except Exception:
        pass
    try:
        from AppKit import NSApplication, NSImage  # type: ignore

        icon_path = ROOT.parent / "AppIcon.icns"
        if icon_path.exists():
            app_inst = NSApplication.sharedApplication()
            img = NSImage.alloc().initWithContentsOfFile_(str(icon_path))
            if img is not None:
                app_inst.setApplicationIconImage_(img)
    except Exception:
        pass


def main() -> None:
    host = os.environ.get("HELIX_LUMA_HOST", "127.0.0.1")
    port = int(os.environ.get("HELIX_LUMA_PORT", "8765"))
    url = f"http://{host}:{port}"

    # Check if an instance is already serving on this port
    already_running = _wait_for_server(url, timeout_sec=0.4)
    server = None
    if not already_running:
        server = _start_uvicorn_thread(host, port)
        if not _wait_for_server(url, timeout_sec=12.0):
            print("[Helix • Luma] 后端启动超时", file=sys.stderr)
            sys.exit(1)

    # Prefer pure native macOS WKWebView via pywebview
    try:
        import webview  # type: ignore

        _configure_macos_branding()
        webview.create_window(
            "Helix • Luma",
            url=url,
            width=1260,
            height=840,
            min_size=(920, 640),
            background_color="#0A0D12",
        )
        webview.start()
        if server is not None:
            server.should_exit = True
        return
    except Exception as exc:
        print(f"[Helix • Luma] 原生 WKWebView 不可用 ({exc})，平滑降级至浏览器窗口", file=sys.stderr)

    # Graceful fallback if pywebview/pyobjc is unavailable
    if Path("/Applications/Google Chrome.app").exists():
        subprocess.Popen(["open", "-na", "Google Chrome", "--args", f"--app={url}"])
    else:
        subprocess.Popen(["open", url])

    if server is not None:
        try:
            while not server.should_exit:
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    main()
