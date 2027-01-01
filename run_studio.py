#!/usr/bin/env python3
"""One-click launcher for Helix • Luma (ClinSwarm Studio v0.1).

Usage on macOS (~/ClinSwarm/):
    /Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 run_studio.py
    # or simply:
    python3.14 run_studio.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402


def _open_browser(url: str) -> None:
    time.sleep(1.0)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    host = os.environ.get("HELIX_LUMA_HOST", "127.0.0.1")
    port = int(os.environ.get("HELIX_LUMA_PORT", "8765"))
    reload_on = os.environ.get("HELIX_LUMA_RELOAD", "0") == "1"
    url = f"http://{host}:{port}"

    print("\n" + "=" * 58)
    print("  Kanade · 奏  |  Dynamic Brain & Notebook Studio v0.3.0")
    print(f"  打开地址: {url}  (dev_reload={'ON' if reload_on else 'OFF'})")
    print("  物理红线: BBB 隐私屏障 · ATP 硬熔断 · 动态拓扑大脑")
    print("=" * 58 + "\n")

    if os.environ.get("HELIX_LUMA_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    uvicorn.run("studio_app:app", host=host, port=port, log_level="info", reload=reload_on)


if __name__ == "__main__":
    main()
