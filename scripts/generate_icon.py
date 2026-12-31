#!/usr/bin/env python3
"""Generate a crisp 1024x1024 macOS app icon PNG for Helix • Luma using Python stdlib only."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path


def ecg_y(t: float) -> float:
    """Normalized P-QRS-T waveform for t in [0, 1]."""
    v = 0.0
    v += 0.14 * math.exp(-(((t - 0.24) / 0.042) ** 2))
    v -= 0.16 * math.exp(-(((t - 0.39) / 0.016) ** 2))
    v += 0.96 * math.exp(-(((t - 0.43) / 0.018) ** 2))
    v -= 0.28 * math.exp(-(((t - 0.475) / 0.019) ** 2))
    v += 0.25 * math.exp(-(((t - 0.68) / 0.068) ** 2))
    return v


def write_png(path: Path, width: int, height: int, rgba: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def generate_icon(out_path: Path, size: int = 512) -> None:
    # Precompute ECG curve points in pixel space
    curve_x = [int(size * (0.10 + 0.80 * i / 320)) for i in range(321)]
    curve_y = [size * (0.56 - 0.30 * ecg_y(i / 320)) for i in range(321)]

    # Build quick lookup from x -> min distance to ECG polyline
    buf = bytearray(size * size * 4)
    half = size / 2.0
    radius = size * 0.42
    power = 5.0  # Apple-like squircle

    for y in range(size):
        ny = (y - half) / radius
        row_off = y * size * 4
        for x in range(size):
            nx = (x - half) / radius
            sq = (abs(nx) ** power + abs(ny) ** power) ** (1.0 / power)
            if sq > 1.02:
                continue

            # Anti-aliased squircle alpha
            edge_alpha = max(0.0, min(1.0, (1.02 - sq) / 0.02))

            # Deep obsidian base + subtle top emerald radial glow
            glow_d = math.hypot((x - half) / size, (y - size * 0.22) / size)
            glow = max(0.0, 1.0 - glow_d * 2.1) * 0.14
            r = 10 + glow * 52
            g = 13 + glow * 211
            b = 18 + glow * 153

            # Subtle inner hairline ring
            if 0.96 < sq <= 1.0:
                r += 22
                g += 28
                b += 36

            # Distance to ECG trace (only evaluate inside horizontal span)
            if size * 0.08 <= x <= size * 0.92:
                idx = int(((x / size) - 0.10) / 0.80 * 320)
                lo = max(0, idx - 6)
                hi = min(320, idx + 6)
                min_d = 999.0
                for k in range(lo, hi + 1):
                    d = math.hypot(x - curve_x[k], y - curve_y[k])
                    if d < min_d:
                        min_d = d

                core_w = size * 0.014
                halo_w = size * 0.055
                if min_d < halo_w:
                    halo = math.exp(-((min_d / (halo_w * 0.42)) ** 2)) * 0.65
                    r = min(255, r + 52 * halo)
                    g = min(255, g + 211 * halo)
                    b = min(255, b + 153 * halo)
                if min_d < core_w:
                    core = max(0.0, 1.0 - (min_d / core_w) ** 2)
                    r = r * (1 - core) + 215 * core
                    g = g * (1 - core) + 255 * core
                    b = b * (1 - core) + 240 * core

            off = row_off + x * 4
            buf[off] = int(max(0, min(255, r)))
            buf[off + 1] = int(max(0, min(255, g)))
            buf[off + 2] = int(max(0, min(255, b)))
            buf[off + 3] = int(edge_alpha * 255)

    write_png(out_path, size, size, bytes(buf))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist/AppIcon.png")
    generate_icon(target, size=512)
    print(f"Generated icon at {target}")
