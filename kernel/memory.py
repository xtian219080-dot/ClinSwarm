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


SEMANTIC_MEMORY_ROOT = DATA_DIR / "notebooks"


def _semantic_memory_path(project_id: str = "global") -> Path:
    safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", (project_id or "global").strip())[:64] or "global"
    p = SEMANTIC_MEMORY_ROOT / safe / "MEMORY.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_semantic_memory_md(project_id: str = "global") -> str:
    """Read human-editable project MEMORY.md (Claude-style transparent semantic memory)."""
    p = _semantic_memory_path(project_id)
    if not p.exists():
        default_md = (
            f"# Kanade 项目语义记忆（{project_id}）\n\n"
            "## 核心目标与偏好\n"
            "- （可自由编辑，Kanade 也会在对话后自动整理关键结论与学习薄弱点到这里）\n\n"
            "## 已掌握与关键结论\n\n"
            "## 待巩固与探索方向\n"
        )
        p.write_text(default_md, encoding="utf-8")
        return default_md
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def write_semantic_memory_md(project_id: str, content: str) -> str:
    p = _semantic_memory_path(project_id)
    clean = (content or "").strip()[:24000]
    p.write_text(clean + ("\n" if clean else ""), encoding="utf-8")
    return clean


def append_semantic_memory_bullet(
    project_id: str,
    bullet: str,
    section: str = "## 已掌握与关键结论",
) -> bool:
    """Append a deduplicated bullet into MEMORY.md under the requested section."""
    clean_b = " ".join((bullet or "").strip().split())[:260]
    if not clean_b or len(clean_b) < 6:
        return False
    current = read_semantic_memory_md(project_id)
    # Deduplicate by normalized substring
    if clean_b[:40].lower() in current.lower():
        return False
    line = f"- {clean_b}"
    if section in current:
        parts = current.split(section, 1)
        updated = parts[0] + section + "\n" + line + "\n" + parts[1].lstrip("\n")
    else:
        updated = current.rstrip() + f"\n\n{section}\n{line}\n"
    write_semantic_memory_md(project_id, updated)
    return True


def _rank_memory_items(items: List[Dict[str, Any]], query: str, limit: int = 12) -> List[Dict[str, Any]]:
    if not query or len(items) <= limit:
        return items[:limit]
    q_terms = set(re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}", query.lower()))
    if not q_terms:
        return items[:limit]
    scored = []
    for idx, it in enumerate(items):
        blob = f"{it.get('key', '')} {it.get('content', '')}".lower()
        hits = sum(1 for t in q_terms if t in blob)
        recency = max(0.0, 1.0 - idx * 0.03)
        scored.append((hits * 3.0 + recency, idx, it))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [it for _sc, _idx, it in scored[:limit]]


GLOBAL_PREFS_PATH = SEMANTIC_MEMORY_ROOT / "_global_preferences.md"
GRAND_SCORE_MAX_CHARS = 900


def read_global_preferences() -> str:
    """Read cross-project personal preferences (strictly separated from project-scoped materials)."""
    GLOBAL_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not GLOBAL_PREFS_PATH.exists():
        default_txt = (
            "# 个人全局偏好（跨项目通用）\n"
            "- （例如：输出偏好、身份背景、常用技术栈；项目专属资料与进度请在对应项目总谱里维护，互不串台）\n"
        )
        GLOBAL_PREFS_PATH.write_text(default_txt, encoding="utf-8")
        return default_txt
    try:
        return GLOBAL_PREFS_PATH.read_text(encoding="utf-8")
    except Exception:
        return ""


def write_global_preferences(content: str) -> str:
    GLOBAL_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean = (content or "").strip()[:4000]
    GLOBAL_PREFS_PATH.write_text(clean + ("\n" if clean else ""), encoding="utf-8")
    return clean


def _grand_score_path(project_id: str = "global") -> Path:
    safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", (project_id or "global").strip())[:64] or "global"
    p = SEMANTIC_MEMORY_ROOT / safe / "GRAND_SCORE.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_grand_score(project_id: str = "global") -> str:
    """Read the project's resident Grand Score (总谱: current task state & progress, ~800 chars)."""
    p = _grand_score_path(project_id)
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8").strip()[:GRAND_SCORE_MAX_CHARS]
    except Exception:
        return ""


def write_grand_score(project_id: str, content: str) -> str:
    p = _grand_score_path(project_id)
    clean = (content or "").strip()[:GRAND_SCORE_MAX_CHARS]
    p.write_text(clean + ("\n" if clean else ""), encoding="utf-8")
    return clean


def update_grand_score_incremental(
    project_id: str,
    *,
    topic: str = "",
    status_line: str = "",
    preference_line: str = "",
) -> str:
    """Incrementally update & deduplicate the project's Grand Score (replacing stale progress lines)."""
    cur = read_grand_score(project_id)
    lines = [ln.strip() for ln in cur.splitlines() if ln.strip()]

    def _upsert(prefix: str, val: str) -> None:
        v = re.sub(r"\s+", " ", (val or "").strip())[:220]
        if not v:
            return
        new_line = f"- {prefix}：{v}"
        for i, ln in enumerate(lines):
            if ln.startswith(f"- {prefix}：") or ln.startswith(f"- {prefix}:"):
                lines[i] = new_line
                return
        lines.append(new_line)

    if topic:
        _upsert("当前主题", topic)
    if status_line:
        _upsert("最新进度", status_line)
    if preference_line:
        _upsert("协作方式", preference_line)

    merged = "\n".join(lines[-10:])[:GRAND_SCORE_MAX_CHARS]
    return write_grand_score(project_id, merged)


def build_cloud_context(project_id: str = "global", query: str = "") -> str:
    """Build context string from global preferences + project Grand Score + mem_shared + MEMORY.md."""
    blocks: List[str] = []

    # 1. Cross-project global personal preferences (only meaningful user lines)
    gprefs = read_global_preferences().strip()
    gp_lines = [
        ln for ln in gprefs.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and "例如：输出偏好" not in ln
    ]
    if gp_lines:
        blocks.append("【全局个人偏好（跨项目通用）】\n" + "\n".join(gp_lines[:12])[:800])

    # 2. Project Grand Score (总谱 — resident task state & progress)
    gscore = read_grand_score(project_id).strip()
    if gscore:
        blocks.append(f"【当前项目总谱（常驻进度锚点 · {project_id}）】\n{gscore}")

    shared = list_shared_memory(project_id=project_id)
    if shared:
        picked = _rank_memory_items(shared, query=query, limit=14)
        lines = [f"- {it.get('key', 'fact')}: {it.get('content', '')}" for it in picked]
        blocks.append("【脱敏共享记忆】\n" + "\n".join(lines))

    # 3. Project MEMORY.md (strictly isolated to current project — no cross-project bleed!)
    md = read_semantic_memory_md(project_id).strip()
    meaningful_lines = [
        ln
        for ln in md.splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and "可自由编辑" not in ln
    ]
    if meaningful_lines:
        blocks.append(f"【项目语义记忆 MEMORY.md ({project_id})】\n" + "\n".join(meaningful_lines[:24])[:1800])

    if not blocks:
        return ""
    raw = "\n\n".join(blocks)
    safe, _ = sanitize_for_cloud(raw, strict_reject=False)
    return safe


def assert_cloud_payload_clean(payload_text: str) -> None:
    """Hard assertion before any cloud call: fails closed if private memory leaks."""
    for secret in get_private_fingerprints():
        if secret in payload_text:
            raise BBBViolationError(
                "BBB 硬断言失败：云端请求载荷包含 mem_private.json 中的私密条目，已物理阻断。"
            )
