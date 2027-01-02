"""Kanade Notebook Workspace (NotebookLM-style Project Sources & Notes, v0.3).

Turns every Kanade Project into a Source-Grounded learning & exploration workspace:
- Upload PDF / Word / PPTX / XLSX / Markdown / TXT / Images as persistent Project Sources
- Import internal Kanade conversations as Project Sources (1-click)
- Import external AI conversations (ChatGPT `conversations.json`, Claude/Gemini JSON/MD/TXT)
- Toggle sources on/off per query, enforce per-source BBB (`local_only` vs `cloud_sanitized`)
- Cross-source CJK-aware chunk retrieval with explicit `[来源: 名称 · 页码/片段]` citations
- Save chat insights as Project Notes and 1-click promote Note -> Source (learning flywheel)
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from kernel.config import DATA_DIR
from kernel.multimodal import (
    _decode_text_bytes,
    _tokenize_cjk_and_words,
    chunk_text_for_retrieval,
    get_attachment_full_text,
    ingest_attachment,
)

NOTEBOOKS_DIR = DATA_DIR / "notebooks"
BBBScope = Literal["cloud_sanitized", "local_only"]


def _safe_proj_dir(project_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", (project_id or "global").strip())[:64] or "global"
    d = NOTEBOOKS_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sources_index_path(project_id: str) -> Path:
    return _safe_proj_dir(project_id) / "sources.json"


def _notes_index_path(project_id: str) -> Path:
    return _safe_proj_dir(project_id) / "notes.json"


def _read_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_json_list(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_chatgpt_conversations(obj: Any) -> Tuple[str, str, int]:
    """Parse ChatGPT official `conversations.json` export (list or single conversation)."""
    convs = obj if isinstance(obj, list) else [obj]
    sections: List[str] = []
    total_turns = 0
    first_title = ""

    for c_idx, conv in enumerate(convs[:25], start=1):
        if not isinstance(conv, dict) or not isinstance(conv.get("mapping"), dict):
            continue
        title = str(conv.get("title") or f"ChatGPT 对话 {c_idx}").strip()
        if not first_title:
            first_title = title
        mapping = conv["mapping"]
        # Collect messages sorted by create_time
        msgs: List[Tuple[float, str, str]] = []
        for node in mapping.values():
            if not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            role = str((msg.get("author") or {}).get("role") or "").lower()
            if role not in ("user", "assistant"):
                continue
            content_obj = msg.get("content") or {}
            parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
            if isinstance(parts, list):
                text = "\n".join(str(p) for p in parts if isinstance(p, str)).strip()
            else:
                text = str(content_obj.get("text") or "").strip() if isinstance(content_obj, dict) else ""
            if not text:
                continue
            ts = float(msg.get("create_time") or 0.0)
            msgs.append((ts, role, text))
        msgs.sort(key=lambda x: x[0])
        if msgs:
            lines = [f"## {title}"]
            for _ts, role, text in msgs:
                label = "用户" if role == "user" else "助手"
                lines.append(f"**{label}**：{text}")
                if role == "user":
                    total_turns += 1
            sections.append("\n\n".join(lines))

    return first_title or "ChatGPT 导出对话", "\n\n---\n\n".join(sections), total_turns


def _extract_generic_json_conversation(obj: Any) -> Tuple[str, str, str, int]:
    """Parse Claude / Gemini / OpenAI message-array JSON exports."""
    # Claude official export: list of chats with `chat_messages`, or single chat dict
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "mapping" in obj[0]:
        title, text, turns = _extract_chatgpt_conversations(obj)
        return title, text, "chatgpt_export", turns
    if isinstance(obj, dict) and "mapping" in obj:
        title, text, turns = _extract_chatgpt_conversations(obj)
        return title, text, "chatgpt_export", turns

    def _from_msg_list(msg_list: List[Any], title: str) -> Tuple[str, int]:
        lines = [f"## {title}"] if title else []
        turns = 0
        for m in msg_list:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("sender") or m.get("author") or "").lower()
            text = ""
            if isinstance(m.get("text"), str):
                text = m["text"]
            elif isinstance(m.get("content"), str):
                text = m["content"]
            elif isinstance(m.get("content"), list):
                text = "\n".join(
                    str(p.get("text") or "") for p in m["content"] if isinstance(p, dict)
                )
            elif isinstance(m.get("parts"), list):
                text = "\n".join(
                    str(p.get("text") if isinstance(p, dict) else p) for p in m["parts"]
                )
            text = text.strip()
            if not text:
                continue
            is_user = role in ("user", "human", "me", "用户")
            label = "用户" if is_user else ("助手" if role else "记录")
            if is_user:
                turns += 1
            lines.append(f"**{label}**：{text}")
        return "\n\n".join(lines), turns

    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "chat_messages" in obj[0]:
        sections = []
        total_turns = 0
        first_title = ""
        for idx, ch in enumerate(obj[:25], start=1):
            t = str(ch.get("name") or ch.get("title") or f"Claude 对话 {idx}").strip()
            if not first_title:
                first_title = t
            sec, cnt = _from_msg_list(ch.get("chat_messages") or [], t)
            if sec:
                sections.append(sec)
                total_turns += cnt
        return first_title or "Claude 导出对话", "\n\n---\n\n".join(sections), "claude_export", total_turns

    if isinstance(obj, dict):
        for key in ("chat_messages", "messages", "turns", "history", "contents"):
            if isinstance(obj.get(key), list):
                title = str(obj.get("title") or obj.get("name") or "导入对话").strip()
                # Handle Kanade/ClinSwarm session export shape `{user_message, assistant_answer}`
                if key == "turns" and obj[key] and isinstance(obj[key][0], dict) and "user_message" in obj[key][0]:
                    lines = [f"## {title}"]
                    for t_idx, tr in enumerate(obj[key], start=1):
                        u = str(tr.get("user_message") or "").strip()
                        a = str(tr.get("assistant_answer") or "").strip()
                        if u:
                            lines.append(f"[第 {t_idx} 轮 · 用户]\n{u}")
                        if a:
                            lines.append(f"[第 {t_idx} 轮 · 助手]\n{a}")
                    return title, "\n\n".join(lines), "kanade_session", len(obj[key])
                sec, cnt = _from_msg_list(obj[key], title)
                origin = "claude_export" if key == "chat_messages" else ("gemini_export" if key == "contents" else "conversation_json")
                return title, sec, origin, cnt

    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and ("role" in obj[0] or "sender" in obj[0]):
        sec, cnt = _from_msg_list(obj, "导入对话")
        return "导入对话", sec, "conversation_json", cnt

    return "", "", "", 0


def parse_conversation_import(
    filename: str,
    raw_bytes: bytes,
) -> Tuple[str, str, str, int]:
    """Parse external or exported conversation files (ChatGPT/Claude/Gemini JSON or MD/TXT)."""
    ext = Path(filename or "chat.txt").suffix.lower()
    raw_text = _decode_text_bytes(raw_bytes).strip()
    if not raw_text:
        raise ValueError("导入的对话文件内容为空")

    if ext == ".json" or raw_text.startswith(("{", "[")):
        try:
            obj = json.loads(raw_text)
            title, parsed_text, origin, turns = _extract_generic_json_conversation(obj)
            if parsed_text.strip():
                return title or Path(filename).stem, parsed_text.strip(), origin, turns
        except Exception:
            pass

    # Markdown / plain text transcript fallback
    turn_markers = len(re.findall(r"(?m)^(用户|User|Human|Q|问|我|Assistant|Claude|ChatGPT|Gemini|Kanade|AI)\s*[:：]", raw_text))
    title = Path(filename or "导入对话.md").stem or "导入对话"
    return title, raw_text, "conversation_text", max(1, turn_markers // 2)


def _save_source_text(project_id: str, src_id: str, text: str) -> Path:
    tdir = _safe_proj_dir(project_id) / "sources_text"
    tdir.mkdir(parents=True, exist_ok=True)
    p = tdir / f"{src_id}.txt"
    p.write_text(text, encoding="utf-8")
    return p


def get_source_full_text(source: Dict[str, Any]) -> str:
    tp = str(source.get("text_path") or "").strip()
    if tp:
        p = Path(tp)
        if p.exists():
            try:
                return p.read_text(encoding="utf-8")
            except Exception:
                pass
    return str(source.get("preview") or "")


def list_notebook_sources(project_id: str) -> List[Dict[str, Any]]:
    items = _read_json_list(_sources_index_path(project_id))
    pub: List[Dict[str, Any]] = []
    for it in items:
        d = dict(it)
        d.pop("text_path", None)
        pub.append(d)
    return pub


def add_file_source_to_notebook(
    *,
    project_id: str,
    filename: str,
    raw_bytes: bytes,
    mime_type: str = "",
    bbb_scope: BBBScope = "cloud_sanitized",
    as_conversation: bool = False,
) -> Dict[str, Any]:
    """Ingest a file (PDF/DOCX/MD/TXT/Image or exported AI conversation) as a persistent Notebook Source."""
    src_id = f"src-{uuid.uuid4().hex[:8]}"
    now = round(time.time(), 2)

    if as_conversation:
        title, text, origin, turns = parse_conversation_import(filename, raw_bytes)
        text_path = _save_source_text(project_id, src_id, text)
        record: Dict[str, Any] = {
            "id": src_id,
            "project_id": project_id,
            "title": title[:100],
            "filename": filename,
            "kind": "conversation",
            "origin": origin,
            "enabled": True,
            "bbb_scope": bbb_scope if bbb_scope in ("cloud_sanitized", "local_only") else "cloud_sanitized",
            "chars": len(text),
            "pages": None,
            "extract_method": origin,
            "text_path": str(text_path),
            "preview": text[:240],
            "meta": {"turns": turns},
            "created_at": now,
        }
    else:
        # Auto-detect ChatGPT/Claude JSON exports even when uploaded via generic file button
        ext = Path(filename or "").suffix.lower()
        auto_conv = False
        if ext == ".json":
            try:
                parsed_obj = json.loads(_decode_text_bytes(raw_bytes))
                _t, _txt, _orig, _turns = _extract_generic_json_conversation(parsed_obj)
                if _txt.strip():
                    auto_conv = True
            except Exception:
                pass
        if auto_conv:
            return add_file_source_to_notebook(
                project_id=project_id,
                filename=filename,
                raw_bytes=raw_bytes,
                mime_type=mime_type,
                bbb_scope=bbb_scope,
                as_conversation=True,
            )

        att = ingest_attachment(filename=filename, raw_bytes=raw_bytes, mime_type=mime_type)
        # Read full extracted text from attachment record
        from kernel.multimodal import get_attachment_record

        full_att = get_attachment_record(att["id"]) or att
        full_text = get_attachment_full_text(full_att).strip()
        text_path = _save_source_text(project_id, src_id, full_text)
        meta = dict(att.get("meta") or {})
        meta["attachment_id"] = att["id"]
        record = {
            "id": src_id,
            "project_id": project_id,
            "title": att.get("filename") or filename,
            "filename": att.get("filename") or filename,
            "kind": att.get("kind") or "document",
            "origin": "upload",
            "enabled": True,
            "bbb_scope": bbb_scope if bbb_scope in ("cloud_sanitized", "local_only") else "cloud_sanitized",
            "chars": len(full_text),
            "pages": meta.get("pages"),
            "extract_method": meta.get("extract_method") or meta.get("ocr_engine") or "",
            "text_path": str(text_path),
            "preview": full_text[:240] if full_text else str(meta.get("extract_hint") or ""),
            "meta": meta,
            "created_at": now,
        }

    items = _read_json_list(_sources_index_path(project_id))
    items.insert(0, record)
    _write_json_list(_sources_index_path(project_id), items)

    pub = dict(record)
    pub.pop("text_path", None)
    return pub


def add_text_source_to_notebook(
    *,
    project_id: str,
    title: str,
    content: str,
    kind: str = "note",
    origin: str = "manual_text",
    bbb_scope: BBBScope = "cloud_sanitized",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    clean = (content or "").strip()
    if not clean:
        raise ValueError("来源内容不能为空")
    src_id = f"src-{uuid.uuid4().hex[:8]}"
    text_path = _save_source_text(project_id, src_id, clean)
    record = {
        "id": src_id,
        "project_id": project_id,
        "title": (title or "未命名资料").strip()[:100],
        "filename": f"{(title or 'note').strip()[:60]}.md",
        "kind": kind,
        "origin": origin,
        "enabled": True,
        "bbb_scope": bbb_scope if bbb_scope in ("cloud_sanitized", "local_only") else "cloud_sanitized",
        "chars": len(clean),
        "pages": None,
        "extract_method": origin,
        "text_path": str(text_path),
        "preview": clean[:240],
        "meta": dict(meta or {}),
        "created_at": round(time.time(), 2),
    }
    items = _read_json_list(_sources_index_path(project_id))
    items.insert(0, record)
    _write_json_list(_sources_index_path(project_id), items)
    pub = dict(record)
    pub.pop("text_path", None)
    return pub


def import_kanade_session_to_notebook(
    *,
    project_id: str,
    session_data: Dict[str, Any],
    bbb_scope: BBBScope = "cloud_sanitized",
) -> Dict[str, Any]:
    """Import an internal Kanade conversation session as a searchable Notebook Source."""
    title = str(session_data.get("title") or session_data.get("session_id") or "历史对话").strip()
    turns = session_data.get("turns") or []
    summary = str(session_data.get("rolling_summary") or "").strip()

    parts: List[str] = [f"# 对话来源：{title}"]
    if summary:
        parts.append(f"【更早对话摘要】\n{summary}")
    for idx, t in enumerate(turns, start=1):
        u = str(t.get("user_message") or "").strip()
        a = str(t.get("assistant_answer") or "").strip()
        if u:
            parts.append(f"[第 {idx} 轮 · 用户]\n{u}")
        if a:
            parts.append(f"[第 {idx} 轮 · Kanade]\n{a}")

    body = "\n\n".join(parts).strip()
    return add_text_source_to_notebook(
        project_id=project_id,
        title=f"💬 {title}",
        content=body,
        kind="conversation",
        origin="kanade_session",
        bbb_scope=bbb_scope,
        meta={"source_session_id": session_data.get("session_id"), "turns": len(turns)},
    )


def update_notebook_source(
    project_id: str,
    source_id: str,
    *,
    enabled: Optional[bool] = None,
    bbb_scope: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    items = _read_json_list(_sources_index_path(project_id))
    for it in items:
        if it.get("id") == source_id:
            if enabled is not None:
                it["enabled"] = bool(enabled)
            if bbb_scope in ("cloud_sanitized", "local_only"):
                it["bbb_scope"] = bbb_scope
            if title is not None and title.strip():
                it["title"] = title.strip()[:100]
            _write_json_list(_sources_index_path(project_id), items)
            pub = dict(it)
            pub.pop("text_path", None)
            return pub
    raise KeyError(f"未找到资料源: {source_id}")


def delete_notebook_source(project_id: str, source_id: str) -> bool:
    items = _read_json_list(_sources_index_path(project_id))
    target = next((x for x in items if x.get("id") == source_id), None)
    if not target:
        return False
    tp = str(target.get("text_path") or "")
    if tp:
        try:
            Path(tp).unlink(missing_ok=True)
        except Exception:
            pass
    _write_json_list(_sources_index_path(project_id), [x for x in items if x.get("id") != source_id])
    return True


# --- Project Notes (Learning Flywheel: Chat Insight -> Note -> Source) ---

def list_notebook_notes(project_id: str) -> List[Dict[str, Any]]:
    return _read_json_list(_notes_index_path(project_id))


def save_notebook_note(project_id: str, title: str, content: str, tags: Optional[List[str]] = None) -> Dict[str, Any]:
    clean = (content or "").strip()
    if not clean:
        raise ValueError("笔记内容不能为空")
    note = {
        "id": f"note-{uuid.uuid4().hex[:8]}",
        "project_id": project_id,
        "title": (title or clean[:24]).strip()[:100],
        "content": clean[:12000],
        "tags": [str(t).strip()[:24] for t in (tags or []) if str(t).strip()][:8],
        "promoted_source_id": None,
        "created_at": round(time.time(), 2),
    }
    items = _read_json_list(_notes_index_path(project_id))
    items.insert(0, note)
    _write_json_list(_notes_index_path(project_id), items[:200])
    return note


def delete_notebook_note(project_id: str, note_id: str) -> bool:
    items = _read_json_list(_notes_index_path(project_id))
    filtered = [x for x in items if x.get("id") != note_id]
    if len(filtered) == len(items):
        return False
    _write_json_list(_notes_index_path(project_id), filtered)
    return True


def promote_note_to_source(project_id: str, note_id: str, bbb_scope: BBBScope = "cloud_sanitized") -> Dict[str, Any]:
    """Convert a saved Project Note into an active Notebook Source (NotebookLM flywheel)."""
    notes = _read_json_list(_notes_index_path(project_id))
    target = next((n for n in notes if n.get("id") == note_id), None)
    if not target:
        raise KeyError(f"未找到笔记: {note_id}")
    src = add_text_source_to_notebook(
        project_id=project_id,
        title=f"📝 {target.get('title', '项目笔记')}",
        content=str(target.get("content") or ""),
        kind="note",
        origin="promoted_note",
        bbb_scope=bbb_scope,
        meta={"note_id": note_id},
    )
    target["promoted_source_id"] = src["id"]
    _write_json_list(_notes_index_path(project_id), notes)
    return src


# --- Document Skeleton (目录/页标题骨架常驻) & Session/Project Attachment Archiving ---

_HEADING_OR_SLIDE_RE = re.compile(
    r"^(?:#{1,4}\s+.+|\[(?:Slide|Page|幻灯片|第)\s*\d+[^\]]*\].*|---+\s*(?:Slide|Page|第\s*\d+\s*[页张])[^-\n]*---+|\s*(?:第[一二三四五六七八九十百\d]+[章节讲篇部分]|专题\s*[一二三四五六七八九十\d]+|[一二三四五六七八九十]+、).{1,60})$",
    re.MULTILINE,
)


def extract_document_skeleton(full_text: str, *, title: str = "", max_entries: int = 36) -> str:
    """Extract a compact permanent outline/slide-heading skeleton from PPT/PDF/doc text."""
    raw = (full_text or "").strip()
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    entries: List[str] = []
    seen: set[str] = set()

    for idx, ln in enumerate(lines):
        if _HEADING_OR_SLIDE_RE.match(ln):
            # If it's a bare [Slide N] marker, attach the next non-empty line as title
            entry = ln
            if re.match(r"^(\[(?:Slide|Page|幻灯片|第)\s*\d+[^\]]*\]|---+\s*(?:Slide|Page|第\s*\d+\s*[页张])[^-]*---+)$", ln):
                if idx + 1 < len(lines) and not _HEADING_OR_SLIDE_RE.match(lines[idx + 1]):
                    entry = f"{ln} {lines[idx + 1][:60]}"
            entry = re.sub(r"\s+", " ", entry)[:90]
            if entry not in seen:
                seen.add(entry)
                entries.append(entry)
                if len(entries) >= max_entries:
                    break

    # Fallback: sample evenly spaced first-lines if no explicit slide/heading markers
    if len(entries) < 3 and len(lines) > 0:
        step = max(1, len(lines) // min(12, len(lines)))
        for i in range(0, len(lines), step):
            cand = re.sub(r"\s+", " ", lines[i])[:80]
            if len(cand) >= 6 and cand not in seen:
                seen.add(cand)
                entries.append(cand)
                if len(entries) >= 12:
                    break

    if not entries:
        return ""
    prefix = f"《{title}》目录骨架：" if title else "文档目录骨架："
    return prefix + " | ".join(entries)


def _session_proj_id(session_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", (session_id or "").strip())[:56]
    return f"_session_{safe}" if safe else "_session_default"


def list_session_attachments(session_id: str) -> List[Dict[str, Any]]:
    if not (session_id or "").strip():
        return []
    return list_notebook_sources(_session_proj_id(session_id))


def archive_attachment_for_context(
    *,
    filename: str,
    extracted_text: str,
    project_id: str = "global",
    session_id: str = "",
    bbb_scope: BBBScope = "cloud_sanitized",
    attachment_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Persist chat-uploaded PPT/PDF/doc so Kanade NEVER forgets it on subsequent turns.

    - Inside a Project (`project_id != "global"`): auto-archives into that Project's Notebook.
    - Inside Daily Chat (`project_id == "global"`): persists at session scope (`_session_<sid>`)
      so all subsequent turns in this chat retain full access and can 1-click promote to a project.
    """
    text = (extracted_text or "").strip()
    if not text:
        return None
    title = (filename or "附件文档").strip()[:120]
    target_pid = project_id if (project_id and project_id != "global") else _session_proj_id(session_id)
    existing = _read_json_list(_sources_index_path(target_pid))
    skeleton = extract_document_skeleton(text, title=title)

    # Deduplicate by filename or attachment_id within the same target store
    for item in existing:
        if (attachment_id and item.get("attachment_id") == attachment_id) or (item.get("title") == title):
            _save_source_text(target_pid, str(item["id"]), text)
            item["char_count"] = len(text)
            item["skeleton"] = skeleton
            item["enabled"] = True
            item["updated_at"] = round(time.time(), 2)
            _write_json_list(_sources_index_path(target_pid), existing)
            return dict(item)

    src_id = f"src-{uuid.uuid4().hex[:8]}"
    text_path = _save_source_text(target_pid, src_id, text)
    item = {
        "id": src_id,
        "project_id": target_pid,
        "attachment_id": attachment_id,
        "title": title,
        "kind": "chat_attachment",
        "bbb_scope": bbb_scope,
        "enabled": True,
        "char_count": len(text),
        "skeleton": skeleton,
        "preview": text[:280].replace("\n", " "),
        "text_path": str(text_path),
        "created_at": round(time.time(), 2),
        "updated_at": round(time.time(), 2),
    }
    existing.insert(0, item)
    _write_json_list(_sources_index_path(target_pid), existing)
    return item


def promote_session_attachment_to_project(
    session_id: str,
    source_id: str,
    target_project_id: str,
) -> Dict[str, Any]:
    """Promote a daily-chat session attachment into a permanent Project Notebook."""
    spid = _session_proj_id(session_id)
    items = _read_json_list(_sources_index_path(spid))
    found = next((s for s in items if s.get("id") == source_id), None)
    if not found:
        raise ValueError(f"Session attachment not found: {source_id}")
    full_text = get_source_full_text(found)
    if not full_text:
        raise ValueError("Attachment has no extracted text to promote")
    promoted = archive_attachment_for_context(
        filename=str(found.get("title") or "会话文档"),
        extracted_text=full_text,
        project_id=target_project_id,
        session_id="",
        bbb_scope=found.get("bbb_scope") or "cloud_sanitized",
        attachment_id=str(found.get("attachment_id") or ""),
    )
    return promoted or found


# --- Source-Grounded Cross-Document Retrieval (Skeleton + Dynamic Chunks) ---

def build_notebook_grounded_context(
    *,
    project_id: str,
    query: str,
    max_chars: int = 24000,
    source_ids_override: Optional[List[str]] = None,
    session_id: Optional[str] = None,
    mounted_project_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Retrieve grounded excerpts + permanent document skeletons across enabled Notebook Sources,
    session-persistent attachments, and cross-project `@notebook` mounts.

    - Small/medium enabled document sets (<= max_chars): pass FULL text directly so models never miss pages.
    - Large document sets: support explicit page-number direct lookup (第5页 / p.5) + relevance chunks + skeletons.
    """
    target_pids: List[str] = []
    if project_id:
        target_pids.append(project_id)
    if session_id:
        spid = _session_proj_id(session_id)
        if spid not in target_pids:
            target_pids.append(spid)
    for mpid in (mounted_project_ids or []):
        clean_mp = str(mpid or "").strip()
        if clean_mp and clean_mp not in target_pids:
            target_pids.append(clean_mp)

    all_sources: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pid in target_pids:
        for s in _read_json_list(_sources_index_path(pid)):
            sid = str(s.get("id") or "")
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                all_sources.append(s)

    if source_ids_override is not None:
        allow = set(source_ids_override)
        enabled_sources = [s for s in all_sources if s.get("id") in allow]
    else:
        enabled_sources = [s for s in all_sources if s.get("enabled", True)]

    if not enabled_sources:
        return {
            "context_text": "",
            "sources_used": [],
            "total_enabled": 0,
            "requires_local_only": False,
        }

    requires_local_only = any(s.get("bbb_scope") == "local_only" for s in enabled_sources)

    # Fast-path: if all enabled sources fit comfortably within max_chars, provide FULL text directly!
    loaded_docs: List[Tuple[Dict[str, Any], str]] = []
    total_text_chars = 0
    for src in enabled_sources:
        ft = get_source_full_text(src).strip()
        if ft:
            loaded_docs.append((src, ft))
            total_text_chars += len(ft) + 80

    if loaded_docs and total_text_chars <= max_chars:
        blocks = [
            "【当前项目/对话资料仓全文（已全量载入，请按本轮问题精准查阅并可据实标注页码/出处，严禁编造不存在的页码）】"
        ]
        used_meta: List[Dict[str, Any]] = []
        for src, ft in loaded_docs:
            sid = str(src.get("id") or "")
            stitle = str(src.get("title") or "资料")
            blocks.append(f"--- [资料全文：{stitle}] ---\n{ft}")
            used_meta.append({"id": sid, "title": stitle, "mode": "full_text"})
        return {
            "context_text": "\n\n".join(blocks),
            "sources_used": used_meta,
            "total_enabled": len(enabled_sources),
            "requires_local_only": requires_local_only,
        }

    q_tokens = set(_tokenize_cjk_and_words(query))
    # Explicit page number lookup boost: 第5页 / 第 5、6 页 / p.5 / page 5
    page_refs = set(re.findall(r"(?:第\s*|p\.?\s*|page\s*)(\d{1,4})(?:\s*页)?", str(query or ""), re.IGNORECASE))

    skeleton_lines: List[str] = []
    candidates: List[Tuple[float, str, str, str, str]] = []
    # (score, source_id, source_title, locator, chunk_text)
    for src, full_text in loaded_docs:
        sid = str(src.get("id") or "")
        stitle = str(src.get("title") or "资料")
        skel = str(src.get("skeleton") or "").strip() or extract_document_skeleton(full_text, title=stitle)
        if skel:
            skeleton_lines.append(f"- {skel[:520]}")
        chunks = chunk_text_for_retrieval(full_text, chunk_size=1100, overlap=140)
        for idx, ch in enumerate(chunks):
            c_tokens = _tokenize_cjk_and_words(ch["text"])
            if not q_tokens:
                score = 2.0 if idx < 3 else 0.5
            else:
                hits = sum(1 for t in c_tokens if t in q_tokens)
                uniq = len(q_tokens.intersection(c_tokens))
                score = uniq * 3.0 + hits / max(1.0, (len(c_tokens) ** 0.5))
            if idx == 0:
                score += 1.5
            if page_refs:
                loc_and_txt = f"{ch['locator']} {ch['text'][:160]}"
                for pnum in page_refs:
                    if re.search(rf"(?:第\s*{pnum}\s*页|Page\s*{pnum}\b|Slide\s*{pnum}\b|P{pnum}\b)", loc_and_txt, re.IGNORECASE):
                        score += 50.0
            candidates.append((score, sid, stitle, ch["locator"], ch["text"]))

    if not candidates:
        return {
            "context_text": "",
            "sources_used": [],
            "total_enabled": len(enabled_sources),
            "requires_local_only": requires_local_only,
        }

    skeleton_block = ""
    if skeleton_lines:
        skeleton_block = "【常驻资料目录骨架（全览每份文档/PPT章节与页标题，永不遗忘）】\n" + "\n".join(skeleton_lines[:10]) + "\n\n"
    chunk_budget = max(3000, max_chars - len(skeleton_block))

    candidates.sort(key=lambda x: -x[0])
    chosen: List[Tuple[str, str, str, str]] = []
    used_chars = 0
    used_source_ids: List[str] = []

    # Ensure every enabled source gets at least its top-1 chunk if space permits
    seen_first: set[str] = set()
    for _sc, sid, stitle, loc, txt in candidates:
        if sid not in seen_first and used_chars + len(txt) + 40 <= chunk_budget:
            seen_first.add(sid)
            chosen.append((sid, stitle, loc, txt))
            used_chars += len(txt) + 40
            if sid not in used_source_ids:
                used_source_ids.append(sid)

    for _sc, sid, stitle, loc, txt in candidates:
        if (sid, stitle, loc, txt) in chosen:
            continue
        if used_chars + len(txt) + 40 > chunk_budget:
            continue
        chosen.append((sid, stitle, loc, txt))
        used_chars += len(txt) + 40
        if sid not in used_source_ids:
            used_source_ids.append(sid)
        if used_chars >= chunk_budget:
            break

    sections = [f"### [来源: {stitle} · {loc}]\n{txt}" for _sid, stitle, loc, txt in chosen]
    header = (
        f"【Kanade Notebook 资料舱（已挂载 {len(enabled_sources)} 份，本次精准召回 {len(chosen)} 段；"
        "引用事实请标注 `[来源: 名称 · 页码/片段]`，若资料中确实没有某内容请坦白告知，严禁编造）】\n"
    )
    return {
        "context_text": header + skeleton_block + "\n\n".join(sections),
        "sources_used": [
            {"id": s["id"], "title": s["title"], "kind": s.get("kind"), "bbb_scope": s.get("bbb_scope"), "project_id": s.get("project_id")}
            for s in enabled_sources
            if s["id"] in used_source_ids
        ],
        "total_enabled": len(enabled_sources),
        "requires_local_only": requires_local_only,
    }
