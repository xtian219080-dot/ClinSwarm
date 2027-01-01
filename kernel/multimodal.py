"""Multimodal Attachment Ingestion & Preprocessing Engine (v0.2.3).

Supports:
- Images (.png, .jpg, .jpeg, .webp, .gif, .bmp) -> pure-Python dimension probe + base64 data_url for vision models
- Documents (.pdf, .docx, .pptx, .xlsx, .txt, .md, .csv, .json, .py, .html, etc.) -> zero-bloat stdlib/local text extraction
- Videos (.mp4, .mov, .mkv, .webm, .avi) -> ffprobe metadata + up to 4 evenly-spaced JPEG keyframes via ffmpeg (graceful fallback if ffmpeg absent)
- Audio (.mp3, .wav, .m4a, .aac, .ogg, .flac) -> metadata ingestion

Security & BBB Invariant:
- All uploaded files stay strictly inside local `DATA_DIR / "uploads"`.
- Before any extracted text or local-vision caption reaches a cloud API, it passes through
  `sanitize_for_cloud` + `assert_cloud_payload_clean`.
- When `local_only_locked` is True, zero bytes leave the local machine.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import shutil
import struct
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kernel.config import DATA_DIR, KernelSettings

UPLOADS_DIR = DATA_DIR / "uploads"
UPLOADS_INDEX_PATH = UPLOADS_DIR / "index.json"

MAX_ATTACHMENT_BYTES = 40 * 1024 * 1024  # 40 MB per file
MAX_EXTRACTED_TEXT_CHARS = 16000
MAX_VISION_IMAGES_PER_RUN = 4
MAX_IMAGE_DATA_URL_BYTES = 4 * 1024 * 1024  # 4 MB cap for inline base64 vision payload

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
DOC_OFFICE_EXTS = {".docx", ".pptx", ".xlsx"}
DOC_PDF_EXTS = {".pdf"}
DOC_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".py", ".js", ".ts", ".tsx", ".jsx", ".html",
    ".css", ".xml", ".log", ".tex", ".r", ".sql", ".sh", ".c", ".cpp", ".h", ".java",
}
ALL_SUPPORTED_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS | DOC_OFFICE_EXTS | DOC_PDF_EXTS | DOC_TEXT_EXTS


def ensure_uploads_dir() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    if not UPLOADS_INDEX_PATH.exists():
        UPLOADS_INDEX_PATH.write_text("[]", encoding="utf-8")


def _read_index() -> List[Dict[str, Any]]:
    ensure_uploads_dir()
    try:
        data = json.loads(UPLOADS_INDEX_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_index(items: List[Dict[str, Any]]) -> None:
    ensure_uploads_dir()
    UPLOADS_INDEX_PATH.write_text(json.dumps(items[:300], ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_filename(name: str) -> str:
    base = Path(name or "attachment.bin").name
    p = Path(base)
    raw_ext = re.sub(r"[^A-Za-z0-9.]+", "", p.suffix.lower())[:16]
    if raw_ext and not raw_ext.startswith("."):
        raw_ext = "." + raw_ext
    stem = p.stem if raw_ext else base
    cleaned_stem = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", stem).strip("._")
    cleaned_stem = cleaned_stem[:84] or "attachment"
    return f"{cleaned_stem}{raw_ext}" if raw_ext else cleaned_stem


def classify_kind(ext: str, mime_type: str = "") -> str:
    e = ext.lower()
    m = (mime_type or "").lower()
    if e in IMAGE_EXTS or m.startswith("image/"):
        return "image"
    if e in VIDEO_EXTS or m.startswith("video/"):
        return "video"
    if e in AUDIO_EXTS or m.startswith("audio/"):
        return "audio"
    if e in DOC_PDF_EXTS or e in DOC_OFFICE_EXTS or e in DOC_TEXT_EXTS or m.startswith("text/") or "pdf" in m:
        return "document"
    return "document"


def _probe_image_dimensions(raw: bytes) -> Tuple[Optional[int], Optional[int]]:
    """Pure-Python PNG/JPEG/GIF/WEBP dimension extractor (no Pillow required)."""
    try:
        # PNG
        if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", raw[16:24])
            return int(w), int(h)
        # GIF
        if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", raw[6:10])
            return int(w), int(h)
        # JPEG
        if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
            idx = 2
            while idx + 9 < len(raw):
                if raw[idx] != 0xFF:
                    idx += 1
                    continue
                marker = raw[idx + 1]
                idx += 2
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    continue
                if idx + 2 > len(raw):
                    break
                seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3) and idx + 7 < len(raw):
                    h, w = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                    return int(w), int(h)
                idx += max(2, seg_len)
        # WEBP (VP8X / VP8 / VP8L)
        if len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            chunk = raw[12:16]
            if chunk == b"VP8X":
                w = 1 + int.from_bytes(raw[24:27], "little")
                h = 1 + int.from_bytes(raw[27:30], "little")
                return w, h
            if chunk == b"VP8 " and len(raw) >= 30:
                w, h = struct.unpack("<HH", raw[26:30])
                return int(w & 0x3FFF), int(h & 0x3FFF)
    except Exception:
        pass
    return None, None


def _decode_text_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx_text(path: Path) -> str:
    parts: List[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        root = ET.fromstring(zf.read("word/document.xml"))
        for p in root.iter():
            if p.tag.endswith("}p"):
                texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
                line = "".join(texts).strip()
                if line:
                    parts.append(line)
    return "\n".join(parts)


def _extract_pptx_text(path: Path) -> str:
    parts: List[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        slides = sorted(
            [n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)],
            key=lambda s: int(re.findall(r"\d+", s)[-1]),
        )
        for idx, sname in enumerate(slides, start=1):
            root = ET.fromstring(zf.read(sname))
            texts = [t.text.strip() for t in root.iter() if t.tag.endswith("}t") and t.text and t.text.strip()]
            if texts:
                parts.append(f"[幻灯片 {idx}] " + " ".join(texts))
    return "\n".join(parts)


def _extract_xlsx_text(path: Path) -> str:
    parts: List[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si"):
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        sheets = sorted([n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)])
        for idx, sh in enumerate(sheets[:4], start=1):
            root = ET.fromstring(zf.read(sh))
            rows_out: List[str] = []
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: List[str] = []
                for c in row:
                    if not c.tag.endswith("}c"):
                        continue
                    ctype = c.attrib.get("t", "")
                    v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                    if v_el is None or v_el.text is None:
                        continue
                    if ctype == "s":
                        try:
                            vals.append(shared[int(v_el.text)])
                        except Exception:
                            vals.append(v_el.text)
                    else:
                        vals.append(v_el.text)
                if vals:
                    rows_out.append(" | ".join(vals))
                if len(rows_out) >= 120:
                    break
            if rows_out:
                parts.append(f"[工作表 {idx}]\n" + "\n".join(rows_out))
    return "\n\n".join(parts)


def _extract_pdf_text(path: Path, raw: bytes) -> Tuple[str, Optional[int]]:
    """Extract PDF text via pypdf/PyPDF2 -> pdftotext -> pure-Python stream fallback."""
    # 1) pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(path))
            pages = len(reader.pages)
            chunks = []
            for i, pg in enumerate(reader.pages[:30], start=1):
                txt = (pg.extract_text() or "").strip()
                if txt:
                    chunks.append(f"[第 {i} 页]\n{txt}")
            if chunks:
                return "\n\n".join(chunks), pages
        except Exception:
            continue

    # 2) pdftotext CLI
    if shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip(), None
        except Exception:
            pass

    # 2.5) macOS native PDFKit (Quartz via PyObjC, bundled with pywebview on macOS)
    try:
        from Foundation import NSURL  # type: ignore
        from Quartz import PDFDocument  # type: ignore

        doc = PDFDocument.alloc().initWithURL_(NSURL.fileURLWithPath_(str(path)))
        if doc is not None:
            pages = int(doc.pageCount())
            pdfkit_chunks: List[str] = []
            for i in range(min(pages, 30)):
                pg = doc.pageAtIndex_(i)
                if pg is not None:
                    txt = str(pg.string() or "").strip()
                    if txt:
                        pdfkit_chunks.append(f"[第 {i + 1} 页]\n{txt}")
            if pdfkit_chunks:
                return "\n\n".join(pdfkit_chunks), pages
    except Exception:
        pass

    # 3) Pure-Python PDF text object & FlateDecode stream extractor
    chunks: List[str] = []
    streams = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        blob = m.group(1)
        try:
            streams.append(zlib.decompress(blob))
        except Exception:
            pass

    for st in streams:
        for tm in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", st):
            try:
                s = tm.group(1).decode("utf-8", errors="ignore")
                s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\").strip()
                if len(s) >= 2:
                    chunks.append(s)
            except Exception:
                continue
    text = " ".join(chunks).strip()
    page_count = len(re.findall(rb"/Type\s*/Page\b", raw)) or None
    return text, page_count


def _extract_video_keyframes(path: Path, att_id: str) -> Tuple[List[str], Dict[str, Any]]:
    """Use ffprobe + ffmpeg (when available on host) to probe video and extract <=4 keyframes."""
    meta: Dict[str, Any] = {"ffmpeg_available": bool(shutil.which("ffmpeg"))}
    frame_paths: List[str] = []

    if shutil.which("ffprobe"):
        try:
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v", "error",
                    "-show_entries", "format=duration:stream=width,height,codec_type",
                    "-of", "json",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                pdata = json.loads(probe.stdout)
                dur = float((pdata.get("format") or {}).get("duration") or 0.0)
                if dur > 0:
                    meta["duration_sec"] = round(dur, 2)
                for st in pdata.get("streams") or []:
                    if st.get("codec_type") == "video":
                        meta["width"] = st.get("width")
                        meta["height"] = st.get("height")
                        break
        except Exception:
            pass

    if shutil.which("ffmpeg"):
        dur = float(meta.get("duration_sec") or 0.0)
        timestamps = (
            [round(dur * frac, 2) for frac in (0.12, 0.38, 0.64, 0.88)]
            if dur >= 2.0
            else [0.0]
        )
        for idx, ts in enumerate(timestamps[:MAX_VISION_IMAGES_PER_RUN], start=1):
            out_img = UPLOADS_DIR / f"{att_id}_frame_{idx}.jpg"
            try:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-ss", str(ts),
                    "-i", str(path),
                    "-frames:v", "1",
                    "-vf", "scale='min(768,iw)':-2",
                    "-q:v", "4",
                    str(out_img),
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=15)
                if proc.returncode == 0 and out_img.exists() and out_img.stat().st_size > 0:
                    frame_paths.append(str(out_img))
            except Exception:
                continue
        meta["keyframes_extracted"] = len(frame_paths)

    return frame_paths, meta


def ingest_attachment(
    filename: str,
    raw_bytes: bytes,
    mime_type: str = "",
) -> Dict[str, Any]:
    """Save and preprocess an uploaded multimodal attachment (image/document/video/audio)."""
    if not raw_bytes:
        raise ValueError("附件内容为空")
    if len(raw_bytes) > MAX_ATTACHMENT_BYTES:
        raise ValueError(f"单个附件体积不能超过 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MB")

    ensure_uploads_dir()
    safe_name = _safe_filename(filename)
    ext = Path(safe_name).suffix.lower()
    guessed_mime = mime_type or (mimetypes.guess_type(safe_name)[0] or "application/octet-stream")
    kind = classify_kind(ext, guessed_mime)

    att_id = f"att-{uuid.uuid4().hex[:10]}"
    stored_path = UPLOADS_DIR / f"{att_id}_{safe_name}"
    stored_path.write_bytes(raw_bytes)

    extracted_text = ""
    meta: Dict[str, Any] = {}
    keyframe_paths: List[str] = []
    preview_data_url = ""

    if kind == "image":
        w, h = _probe_image_dimensions(raw_bytes)
        if w and h:
            meta["width"] = w
            meta["height"] = h
        if len(raw_bytes) <= MAX_IMAGE_DATA_URL_BYTES:
            img_mime = guessed_mime if guessed_mime.startswith("image/") else "image/png"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            preview_data_url = f"data:{img_mime};base64,{b64}"
        meta["vision_ready"] = bool(preview_data_url)
    elif kind == "video":
        keyframe_paths, vmeta = _extract_video_keyframes(stored_path, att_id)
        meta.update(vmeta)
        if keyframe_paths:
            first_bytes = Path(keyframe_paths[0]).read_bytes()
            if len(first_bytes) <= MAX_IMAGE_DATA_URL_BYTES:
                preview_data_url = "data:image/jpeg;base64," + base64.b64encode(first_bytes).decode("ascii")
        elif not meta.get("ffmpeg_available"):
            meta["note"] = "本机未安装 ffmpeg，已保留视频元信息；安装 ffmpeg 后可自动抽帧识图"
    elif kind == "audio":
        if shutil.which("ffprobe"):
            try:
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(stored_path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if probe.returncode == 0 and probe.stdout.strip():
                    dur = float((json.loads(probe.stdout).get("format") or {}).get("duration") or 0.0)
                    if dur > 0:
                        meta["duration_sec"] = round(dur, 2)
            except Exception:
                pass
    else:
        # Document extraction
        try:
            if ext == ".docx":
                extracted_text = _extract_docx_text(stored_path)
            elif ext == ".pptx":
                extracted_text = _extract_pptx_text(stored_path)
            elif ext == ".xlsx":
                extracted_text = _extract_xlsx_text(stored_path)
            elif ext == ".pdf":
                extracted_text, pages = _extract_pdf_text(stored_path, raw_bytes)
                if pages:
                    meta["pages"] = pages
            else:
                extracted_text = _decode_text_bytes(raw_bytes)
        except Exception as exc:
            meta["extract_error"] = f"{type(exc).__name__}: {exc}"

        extracted_text = extracted_text.strip()
        if len(extracted_text) > MAX_EXTRACTED_TEXT_CHARS:
            meta["truncated"] = True
            extracted_text = extracted_text[:MAX_EXTRACTED_TEXT_CHARS]
        meta["extracted_chars"] = len(extracted_text)

    record = {
        "id": att_id,
        "filename": safe_name,
        "ext": ext,
        "mime_type": guessed_mime,
        "kind": kind,
        "size_bytes": len(raw_bytes),
        "stored_path": str(stored_path),
        "keyframe_paths": keyframe_paths,
        "extracted_text": extracted_text,
        "preview_text": extracted_text[:240] if extracted_text else "",
        "meta": meta,
        "created_at": round(time.time(), 2),
    }

    items = _read_index()
    items.insert(0, record)
    _write_index(items)

    public_record = dict(record)
    public_record.pop("stored_path", None)
    public_record.pop("keyframe_paths", None)
    public_record["preview_data_url"] = preview_data_url
    return public_record


def get_attachment_record(att_id: str) -> Optional[Dict[str, Any]]:
    for item in _read_index():
        if item.get("id") == att_id:
            return item
    return None


def delete_attachment(att_id: str) -> bool:
    items = _read_index()
    target = next((x for x in items if x.get("id") == att_id), None)
    if not target:
        return False
    for p_str in [target.get("stored_path"), *(target.get("keyframe_paths") or [])]:
        if p_str:
            try:
                Path(p_str).unlink(missing_ok=True)
            except Exception:
                pass
    _write_index([x for x in items if x.get("id") != att_id])
    return True


def load_attachment_vision_images(records: List[Dict[str, Any]], max_images: int = MAX_VISION_IMAGES_PER_RUN) -> List[Dict[str, str]]:
    """Build OpenAI-compatible image_url dicts from image attachments and video keyframes."""
    images: List[Dict[str, str]] = []
    for rec in records:
        if len(images) >= max_images:
            break
        kind = rec.get("kind")
        if kind == "image":
            p = Path(str(rec.get("stored_path") or ""))
            if p.exists():
                raw = p.read_bytes()
                if len(raw) <= MAX_IMAGE_DATA_URL_BYTES:
                    mime = rec.get("mime_type") or "image/png"
                    if not str(mime).startswith("image/"):
                        mime = "image/png"
                    images.append(
                        {
                            "filename": rec.get("filename", "image"),
                            "kind": "image",
                            "data_url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
                        }
                    )
        elif kind == "video":
            for idx, kf_str in enumerate(rec.get("keyframe_paths") or [], start=1):
                if len(images) >= max_images:
                    break
                kp = Path(str(kf_str))
                if kp.exists():
                    raw = kp.read_bytes()
                    if len(raw) <= MAX_IMAGE_DATA_URL_BYTES:
                        images.append(
                            {
                                "filename": f"{rec.get('filename', 'video')}#frame{idx}",
                                "kind": "video_frame",
                                "data_url": f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}",
                            }
                        )
    return images


async def prepare_multimodal_context(
    attachment_ids: Optional[List[str]],
    adapter: Any,
    settings: KernelSettings,
    local_only_locked: bool = False,
    will_use_cloud: bool = True,
) -> Dict[str, Any]:
    """Assemble document text, vision image payloads, and local-vision visual briefs for a run."""
    if not attachment_ids:
        return {
            "records": [],
            "count": 0,
            "doc_context": "",
            "vision_images": [],
            "visual_brief": "",
            "summary_label": "",
            "history_tag": "",
        }

    records: List[Dict[str, Any]] = []
    seen = set()
    for aid in attachment_ids:
        if aid in seen:
            continue
        seen.add(aid)
        rec = get_attachment_record(aid)
        if rec:
            records.append(rec)

    if not records:
        return {
            "records": [],
            "count": 0,
            "doc_context": "",
            "vision_images": [],
            "visual_brief": "",
            "summary_label": "",
            "history_tag": "",
        }

    doc_sections: List[str] = []
    counts = {"image": 0, "document": 0, "video": 0, "audio": 0}
    names: List[str] = []

    for rec in records:
        k = rec.get("kind", "document")
        counts[k] = counts.get(k, 0) + 1
        fname = str(rec.get("filename", "file"))
        names.append(fname)
        meta = rec.get("meta") or {}

        if k == "document":
            txt = str(rec.get("extracted_text") or "").strip()
            if txt:
                pages_str = f" · {meta['pages']}页" if meta.get("pages") else ""
                doc_sections.append(
                    f"### 📄 附件文档：{fname}（{len(txt)} 字{pages_str}）\n{txt[:6000]}"
                )
            else:
                doc_sections.append(
                    f"### 📄 附件文档：{fname}（未能提取纯文本，可能为扫描件或二进制格式，体积 {rec.get('size_bytes', 0)} bytes）"
                )
        elif k == "image":
            dim = f"{meta.get('width')}×{meta.get('height')}" if meta.get("width") and meta.get("height") else "未知分辨率"
            doc_sections.append(f"### 🖼️ 附件图片：{fname}（{dim}，{rec.get('size_bytes', 0) // 1024} KB）")
        elif k == "video":
            dur = f"{meta.get('duration_sec')}s" if meta.get("duration_sec") else "未知时长"
            kfs = int(meta.get("keyframes_extracted") or 0)
            note = f" · {meta['note']}" if meta.get("note") else ""
            doc_sections.append(f"### 🎬 附件视频：{fname}（时长 {dur}，已抽取关键帧 {kfs} 帧{note}）")
        elif k == "audio":
            dur = f"{meta.get('duration_sec')}s" if meta.get("duration_sec") else "未知时长"
            doc_sections.append(f"### 🎵 附件音频：{fname}（时长 {dur}，{rec.get('size_bytes', 0) // 1024} KB）")

    vision_images = load_attachment_vision_images(records)
    visual_brief = ""

    # If visual attachments exist and cloud text-only models may be called, use local MLX VLM
    # to generate a structured visual/OCR brief first (0 cost + compatible with text-only cloud APIs!)
    if vision_images and will_use_cloud and not local_only_locked:
        try:
            vis_res = await adapter.call_local_mlx(
                prompt=(
                    f"用户上传了 {len(vision_images)} 张视觉内容（图片或视频关键帧）。"
                    "请用简洁、客观、高密度的中文逐项描述画面中的全部关键文字（OCR）、图表数值、医学影像/结构特征与关键细节（不超过 500 字）："
                ),
                system_prompt="你是本地多模态视觉理解与 OCR 提纯助手，客观准确地提取视觉与文字信息，不臆测未出现的内容。",
                settings=settings,
                max_tokens=600,
                images=vision_images,
            )
            if vis_res.ok and vis_res.content.strip():
                visual_brief = vis_res.content.strip()
        except Exception:
            visual_brief = ""

    parts: List[str] = []
    if counts["document"]:
        parts.append(f"{counts['document']} 份文档")
    if counts["image"]:
        parts.append(f"{counts['image']} 张图片")
    if counts["video"]:
        parts.append(f"{counts['video']} 个视频")
    if counts["audio"]:
        parts.append(f"{counts['audio']} 个音频")
    summary_label = f"已载入多模态附件：{' · '.join(parts)}"
    history_tag = f"[附件: {', '.join(names[:4])}]"

    doc_context = "\n\n".join(doc_sections)
    if visual_brief:
        doc_context += f"\n\n### 👁️ 本地视觉模型预解析摘要（图片/视频关键帧）\n{visual_brief}"

    return {
        "records": records,
        "count": len(records),
        "doc_context": doc_context,
        "vision_images": vision_images,
        "visual_brief": visual_brief,
        "summary_label": summary_label,
        "history_tag": history_tag,
    }
