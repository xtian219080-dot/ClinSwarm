"""Blood-Brain Barrier (BBB) Dual-Track Memory Engine.

Physical separation invariant:
- `data/mem_private.json`: Strictly local-only. NEVER serialized or injected into any cloud API call.
- `data/mem_shared.json`: Desensitized shared memory allowed to be referenced in swarm runs.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kernel.config import DATA_DIR

PRIVATE_MEM_PATH = DATA_DIR / "mem_private.json"
SHARED_MEM_PATH = DATA_DIR / "mem_shared.json"


class BBBViolationError(RuntimeError):
    """Raised when a cloud-bound payload attempts to carry private memory."""


def _read_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_list(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_memory_files() -> None:
    if not SHARED_MEM_PATH.exists():
        _write_list(
            SHARED_MEM_PATH,
            [
                {
                    "id": "shared-seed-1",
                    "key": "coding_style",
                    "content": "偏好极简高可读性代码、清晰契约接口与零冗余依赖。",
                    "project_id": "global",
                    "created_at": time.time(),
                }
            ],
        )
    if not PRIVATE_MEM_PATH.exists():
        _write_list(PRIVATE_MEM_PATH, [])


def list_shared_memory(project_id: Optional[str] = None) -> List[Dict[str, Any]]:
    ensure_memory_files()
    items = _read_list(SHARED_MEM_PATH)
    if project_id:
        return [
            it for it in items if it.get("project_id") in (project_id, "global", None)
        ]
    return items


def list_private_memory() -> List[Dict[str, Any]]:
    """Local-only UI inspection of private memory."""
    ensure_memory_files()
    return _read_list(PRIVATE_MEM_PATH)


def add_memory(
    track: str,
    key: str,
    content: str,
    project_id: str = "global",
) -> Dict[str, Any]:
    ensure_memory_files()
    path = PRIVATE_MEM_PATH if track == "private" else SHARED_MEM_PATH
    items = _read_list(path)
    entry = {
        "id": f"{track[:4]}-{uuid.uuid4().hex[:8]}",
        "key": key.strip() or "note",
        "content": content.strip(),
        "project_id": project_id,
        "created_at": time.time(),
    }
    items.insert(0, entry)
    _write_list(path, items)
    return entry


def delete_memory(track: str, entry_id: str) -> bool:
    ensure_memory_files()
    path = PRIVATE_MEM_PATH if track == "private" else SHARED_MEM_PATH
    items = _read_list(path)
    filtered = [it for it in items if it.get("id") != entry_id]
    if len(filtered) == len(items):
        return False
    _write_list(path, filtered)
    return True


def clear_shared_memory() -> int:
    ensure_memory_files()
    items = _read_list(SHARED_MEM_PATH)
    count = len(items)
    _write_list(SHARED_MEM_PATH, [])
    return count


def get_private_fingerprints() -> List[str]:
    """Return sensitive strings from mem_private.json for outbound cloud scrubbing."""
    ensure_memory_files()
    private_items = _read_list(PRIVATE_MEM_PATH)
    fingerprints: List[str] = []
    for item in private_items:
        val = str(item.get("content", "")).strip()
        if len(val) >= 4:
            fingerprints.append(val)
    return fingerprints


def sanitize_for_cloud(
    text: str,
    strict_reject: bool = False,
) -> Tuple[str, int]:
    """Physically filter out any mem_private.json content before cloud API dispatch.

    Returns (sanitized_text, redaction_count).
    If strict_reject=True and private content is detected, raises BBBViolationError.
    """
    if not text:
        return text, 0
    fingerprints = get_private_fingerprints()
    redactions = 0
    sanitized = text
    for secret in fingerprints:
        if secret in sanitized:
            if strict_reject:
                raise BBBViolationError(
                    "BBB 物理屏障拦截：检测到 mem_private.json 私密内容试图进入云端请求。"
                )
            sanitized = sanitized.replace(secret, "[BBB_REDACTED]")
            redactions += 1
    # Also redact common accidental API key patterns just in case
    api_key_pattern = re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b")
    sanitized, key_subs = api_key_pattern.subn("[KEY_REDACTED]", sanitized)
    redactions += key_subs
    return sanitized, redactions


def build_cloud_context(project_id: str = "global") -> str:
    """Build context string exclusively from mem_shared.json, never mem_private.json."""
    shared = list_shared_memory(project_id=project_id)
    if not shared:
        return ""
    lines = [f"- {it.get('key', 'fact')}: {it.get('content', '')}" for it in shared[:12]]
    raw = "【脱敏共享记忆】\n" + "\n".join(lines)
    safe, _ = sanitize_for_cloud(raw, strict_reject=False)
    return safe


def assert_cloud_payload_clean(payload_text: str) -> None:
    """Hard assertion before any cloud call: fails closed if private memory leaks."""
    for secret in get_private_fingerprints():
        if secret in payload_text:
            raise BBBViolationError(
                "BBB 硬断言失败：云端请求载荷包含 mem_private.json 中的私密条目，已物理阻断。"
            )
