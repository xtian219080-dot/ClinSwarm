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
MAX_EXTRACTED_TEXT_CHARS = 120000  # Store up to 120k chars on disk for full textbooks / review PDFs
MAX_INLINE_INDEX_CHARS = 16000
MAX_DOC_CONTEXT_CHARS = 10000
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


def _ocr_cgimage_macos_vision(cg_image: Any) -> str:
    """Run macOS native offline Apple Vision OCR (VNRecognizeTextRequest) on a CGImage."""
    import Vision  # type: ignore

    results: List[str] = []

    def _handler(request: Any, error: Any) -> None:
        if error is not None:
            return
        observations = request.results() or []
        for obs in observations:
            cands = obs.topCandidates_(1)
            if cands and len(cands) > 0:
                s = str(cands[0].string() or "").strip()
                if s:
                    results.append(s)

    req = Vision.VNRecognizeTextRequest.alloc().initWithCompletionHandler_(_handler)
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    try:
        req.setRecognitionLanguages_(["zh-Hans", "zh-Hant", "en-US"])
    except Exception:
        pass
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
    ok, _err = handler.performRequests_error_([req], None)
    if not ok:
        return ""
    return "\n".join(results).strip()


def ocr_image_offline(image_path: Path) -> Tuple[str, str]:
    """Zero-MLX-VRAM offline OCR for images: macOS Apple Vision -> tesseract CLI."""
    # 1) macOS native Apple Vision (fast, high-accuracy CJK + English)
    try:
        from Foundation import NSURL  # type: ignore
        import Quartz  # type: ignore

        url = NSURL.fileURLWithPath_(str(image_path))
        img_src = Quartz.CGImageSourceCreateWithURL(url, None)
        if img_src is not None:
            cg_img = Quartz.CGImageSourceCreateImageAtIndex(img_src, 0, None)
            if cg_img is not None:
                text = _ocr_cgimage_macos_vision(cg_img)
                if text:
                    return text, "macos_vision_ocr"
    except Exception:
        pass

    # 2) tesseract CLI fallback (Linux / Homebrew)
    if shutil.which("tesseract"):
        for lang_args in (["-l", "chi_sim+eng"], []):
            try:
                proc = subprocess.run(
                    ["tesseract", str(image_path), "stdout", *lang_args],
                    capture_output=True,
                    text=True,
                    timeout=18,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.strip(), "tesseract_ocr"
            except Exception:
                continue

    return "", ""


def _ocr_scanned_pdf_offline(pdf_path: Path, max_pages: int = 20) -> Tuple[str, Optional[int], str]:
    """Offline OCR for image/scanned PDFs: macOS PDFKit render + Vision OCR -> pdftoppm + tesseract."""
    # 1) macOS Quartz PDFDocument render -> Apple Vision OCR
    try:
        from Foundation import NSURL  # type: ignore
        import Quartz  # type: ignore

        doc = Quartz.PDFDocument.alloc().initWithURL_(NSURL.fileURLWithPath_(str(pdf_path)))
        if doc is not None:
            total_pages = int(doc.pageCount())
            chunks: List[str] = []
            for idx in range(min(total_pages, max_pages)):
                page = doc.pageAtIndex_(idx)
                if page is None:
                    continue
                rect = page.boundsForBox_(Quartz.kPDFDisplayBoxMediaBox)
                scale = 2.0
                width = max(1, int(rect.size.width * scale))
                height = max(1, int(rect.size.height * scale))
                # Cap bitmap size to avoid excess RAM on ultra-large posters
                if width > 2200:
                    ratio = 2200.0 / float(width)
                    width = 2200
                    height = max(1, int(height * ratio))
                    scale *= ratio
                color_space = Quartz.CGColorSpaceCreateDeviceRGB()
                ctx = Quartz.CGBitmapContextCreate(
                    None,
                    width,
                    height,
                    8,
                    width * 4,
                    color_space,
                    Quartz.kCGImageAlphaPremultipliedLast,
                )
                if ctx is None:
                    continue
                Quartz.CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0)
                Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, width, height))
                Quartz.CGContextScaleCTM(ctx, scale, scale)
                page.drawWithBox_toContext_(Quartz.kPDFDisplayBoxMediaBox, ctx)
                cg_img = Quartz.CGBitmapContextCreateImage(ctx)
                if cg_img is None:
                    continue
                pg_text = _ocr_cgimage_macos_vision(cg_img)
                if pg_text:
                    chunks.append(f"[第 {idx + 1} 页 · OCR]\n{pg_text}")
            if chunks:
                return "\n\n".join(chunks), total_pages, "macos_vision_pdf_ocr"
    except Exception:
        pass

    # 2) pdftoppm + tesseract CLI fallback
    if shutil.which("pdftoppm") and shutil.which("tesseract"):
        import tempfile

        try:
            with tempfile.TemporaryDirectory(prefix="kanade_pdfocr_") as tmpdir:
                prefix = Path(tmpdir) / "page"
                proc = subprocess.run(
                    ["pdftoppm", "-png", "-r", "180", "-f", "1", "-l", str(max_pages), str(pdf_path), str(prefix)],
                    capture_output=True,
                    timeout=35,
                )
                if proc.returncode == 0:
                    imgs = sorted(Path(tmpdir).glob("page-*.png"))
                    chunks = []
                    for i, img_p in enumerate(imgs, start=1):
                        txt, _eng = ocr_image_offline(img_p)
                        if txt:
                            chunks.append(f"[第 {i} 页 · OCR]\n{txt}")
                    if chunks:
                        return "\n\n".join(chunks), len(imgs), "tesseract_pdf_ocr"
        except Exception:
            pass

    return "", None, ""


def _meaningful_char_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", text or ""))


def _extract_pdf_text_detailed(path: Path, raw: bytes) -> Tuple[str, Optional[int], str]:
    """5-tier PDF text extraction:
    1) pypdf / PyPDF2
    2) pdftotext CLI
    3) macOS native PDFKit (Quartz.PDFDocument)
    4) Pure-Python PDF text stream fallback
    5) Offline scanned-PDF OCR (macOS Apple Vision / pdftoppm+tesseract)
    """
    detected_pages: Optional[int] = None

    # 1) pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(path))
            pages = len(reader.pages)
            detected_pages = pages
            chunks = []
            for i, pg in enumerate(reader.pages[:80], start=1):
                txt = (pg.extract_text() or "").strip()
                if txt:
                    chunks.append(f"[第 {i} 页]\n{txt}")
            joined = "\n\n".join(chunks).strip()
            if _meaningful_char_count(joined) >= 20:
                return joined, pages, mod_name
        except Exception:
            continue

    # 2) pdftotext CLI
    if shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            out_txt = (proc.stdout or "").strip()
            if proc.returncode == 0 and _meaningful_char_count(out_txt) >= 20:
                return out_txt, detected_pages, "pdftotext"
        except Exception:
            pass

    # 3) macOS native PDFKit (Quartz via PyObjC, bundled with pywebview on macOS)
    try:
        from Foundation import NSURL  # type: ignore
        from Quartz import PDFDocument  # type: ignore

        doc = PDFDocument.alloc().initWithURL_(NSURL.fileURLWithPath_(str(path)))
        if doc is not None:
            pages = int(doc.pageCount())
            detected_pages = pages
            pdfkit_chunks: List[str] = []
            for i in range(min(pages, 80)):
                pg = doc.pageAtIndex_(i)
                if pg is not None:
                    txt = str(pg.string() or "").strip()
                    if txt:
                        pdfkit_chunks.append(f"[第 {i + 1} 页]\n{txt}")
            joined = "\n\n".join(pdfkit_chunks).strip()
            if _meaningful_char_count(joined) >= 20:
                return joined, pages, "macos_pdfkit"
    except Exception:
        pass

    # 4) Pure-Python PDF text object & FlateDecode stream extractor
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
    page_count = detected_pages or (len(re.findall(rb"/Type\s*/Page\b", raw)) or None)
    if _meaningful_char_count(text) >= 12:
        return text, page_count, "pdf_stream_fallback"

    # 5) Scanned / image-based PDF fallback via offline OCR
    ocr_text, ocr_pages, ocr_method = _ocr_scanned_pdf_offline(path)
    if ocr_text:
        return ocr_text, ocr_pages or page_count, ocr_method

    return text, page_count, "empty"


def _extract_pdf_text(path: Path, raw: bytes) -> Tuple[str, Optional[int]]:
    """Extract PDF text via 5-tier pipeline (backward-compatible 2-tuple signature)."""
    text, pages, _method = _extract_pdf_text_detailed(path, raw)
    return text, pages


def _tokenize_cjk_and_words(text: str) -> List[str]:
    """Lightweight tokenizer for Chinese bigrams + Latin/numeric words (zero deps)."""
    lowered = (text or "").lower()
    tokens: List[str] = []
    tokens.extend(re.findall(r"[a-z0-9_]{2,}", lowered))
    for seg in re.findall(r"[\u4e00-\u9fff]+", lowered):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i : i + 2])
    return tokens


def chunk_text_for_retrieval(
    text: str,
    chunk_size: int = 900,
    overlap: int = 120,
) -> List[Dict[str, Any]]:
    """Split long document text into page-aware overlapping chunks."""
    clean = (text or "").strip()
    if not clean:
        return []
    paragraphs = re.split(r"\n{2,}", clean)
    chunks: List[Dict[str, Any]] = []
    cur_parts: List[str] = []
    cur_len = 0
    current_page = ""

    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        pg_m = re.match(r"^\[第\s*(\d+)\s*页[^\]]*\]", p)
        if pg_m:
            current_page = f"第{pg_m.group(1)}页"
        if cur_len + len(p) + 2 > chunk_size and cur_parts:
            body = "\n\n".join(cur_parts).strip()
            chunks.append({"idx": len(chunks) + 1, "locator": current_page or f"片段{len(chunks) + 1}", "text": body})
            tail = body[-overlap:] if overlap > 0 and len(body) > overlap else ""
            cur_parts = [tail, p] if tail else [p]
            cur_len = sum(len(x) for x in cur_parts)
        else:
            cur_parts.append(p)
            cur_len += len(p) + 2

    if cur_parts:
        body = "\n\n".join(cur_parts).strip()
        if body:
            chunks.append({"idx": len(chunks) + 1, "locator": current_page or f"片段{len(chunks) + 1}", "text": body})
    return chunks


def retrieve_relevant_chunks(
    text: str,
    query: str = "",
    max_chars: int = MAX_DOC_CONTEXT_CHARS,
) -> str:
    """Return full text if within budget, else opening overview + top BM25-scored chunks in order."""
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean

    chunks = chunk_text_for_retrieval(clean, chunk_size=900, overlap=100)
    if not chunks:
        return clean[:max_chars]

    q_tokens = set(_tokenize_cjk_and_words(query))
    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for i, ch in enumerate(chunks):
        c_tokens = _tokenize_cjk_and_words(ch["text"])
        if not q_tokens:
            score = 1.0 if i < 6 else 0.2
        else:
            hits = sum(1 for t in c_tokens if t in q_tokens)
            unique_hits = len(q_tokens.intersection(c_tokens))
            score = unique_hits * 3.0 + hits / max(1.0, (len(c_tokens) ** 0.5))
        # Slight boost to opening chunk (title / table of contents)
        if i == 0:
            score += 2.0
        scored.append((score, i, ch))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: List[int] = []
    used_chars = 0
    for _sc, idx, ch in scored:
        piece_len = len(ch["text"]) + 24
        if used_chars + piece_len > max_chars and chosen_indices:
            continue
        chosen_indices.append(idx)
        used_chars += piece_len
        if used_chars >= max_chars:
            break

    chosen_indices.sort()
    out_parts = [f"（{chunks[i]['locator']}）\n{chunks[i]['text']}" for i in chosen_indices]
    header = f"【已从全文 {len(clean)} 字中智能召回 {len(chosen_indices)}/{len(chunks)} 个高相关片段】\n"
    return header + "\n\n---\n\n".join(out_parts)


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


def get_attachment_full_text(rec: Dict[str, Any]) -> str:
    """Return full extracted text (reading sidecar .txt file if document exceeded inline cap)."""
    text_path = str(rec.get("text_path") or "").strip()
    if text_path:
        p = Path(text_path)
        if p.exists():
            try:
                return p.read_text(encoding="utf-8")
            except Exception:
                pass
    return str(rec.get("extracted_text") or "")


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
        # Instant zero-MLX-VRAM offline OCR (macOS Apple Vision / tesseract)
        ocr_text, ocr_engine = ocr_image_offline(stored_path)
        if ocr_text:
            extracted_text = ocr_text[:MAX_EXTRACTED_TEXT_CHARS]
            meta["ocr_engine"] = ocr_engine
            meta["ocr_chars"] = len(extracted_text)
            meta["extracted_chars"] = len(extracted_text)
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
        extract_method = "text_decode"
        try:
            if ext == ".docx":
                extracted_text = _extract_docx_text(stored_path)
                extract_method = "docx_xml"
            elif ext == ".pptx":
                extracted_text = _extract_pptx_text(stored_path)
                extract_method = "pptx_xml"
            elif ext == ".xlsx":
                extracted_text = _extract_xlsx_text(stored_path)
                extract_method = "xlsx_xml"
            elif ext == ".pdf":
                extracted_text, pages, extract_method = _extract_pdf_text_detailed(stored_path, raw_bytes)
                if pages:
                    meta["pages"] = pages
            else:
                extracted_text = _decode_text_bytes(raw_bytes)
        except Exception as exc:
            meta["extract_error"] = f"{type(exc).__name__}: {exc}"
            extract_method = "error"

        extracted_text = extracted_text.strip()
        if len(extracted_text) > MAX_EXTRACTED_TEXT_CHARS:
            meta["truncated"] = True
            extracted_text = extracted_text[:MAX_EXTRACTED_TEXT_CHARS]
        meta["extracted_chars"] = len(extracted_text)
        meta["extract_method"] = extract_method
        if ext == ".pdf" and not extracted_text:
            meta["extract_hint"] = (
                "未提取到 PDF 正文：请确认已安装 pypdf（pip install pypdf），"
                "若为扫描件请在 macOS 环境下启用 Vision/Quartz OCR。"
            )

    text_path_str = ""
    inline_text = extracted_text
    if len(extracted_text) > MAX_INLINE_INDEX_CHARS:
        txt_file = UPLOADS_DIR / f"{att_id}_text.txt"
        txt_file.write_text(extracted_text, encoding="utf-8")
        text_path_str = str(txt_file)
        inline_text = extracted_text[:MAX_INLINE_INDEX_CHARS]

    record = {
        "id": att_id,
        "filename": safe_name,
        "ext": ext,
        "mime_type": guessed_mime,
        "kind": kind,
        "size_bytes": len(raw_bytes),
        "stored_path": str(stored_path),
        "text_path": text_path_str,
        "keyframe_paths": keyframe_paths,
        "extracted_text": inline_text,
        "preview_text": extracted_text[:240] if extracted_text else "",
        "meta": meta,
        "created_at": round(time.time(), 2),
    }

    items = _read_index()
    items.insert(0, record)
    _write_index(items)

    public_record = dict(record)
    public_record.pop("stored_path", None)
    public_record.pop("text_path", None)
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
    for p_str in [target.get("stored_path"), target.get("text_path"), *(target.get("keyframe_paths") or [])]:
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


MAX_PDF_INLINE_BYTES = 12 * 1024 * 1024  # 12 MB cap for native Vertex AI PDF inlineData


def load_attachment_pdf_docs(
    records: List[Dict[str, Any]],
    max_pdfs: int = 2,
) -> List[Dict[str, str]]:
    """Load uploaded PDF bytes as base64 payloads for native multimodal models (e.g. Vertex Gemini/Claude)."""
    pdfs: List[Dict[str, str]] = []
    for rec in records:
        if len(pdfs) >= max_pdfs:
            break
        fname = str(rec.get("filename") or "document.pdf")
        mime = str(rec.get("mime_type") or "").lower()
        if not (fname.lower().endswith(".pdf") or mime == "application/pdf"):
            continue
        p = Path(str(rec.get("stored_path", "")))
        if not p.exists():
            continue
        try:
            raw = p.read_bytes()
        except Exception:
            continue
        if 0 < len(raw) <= MAX_PDF_INLINE_BYTES:
            b64 = base64.b64encode(raw).decode("ascii")
            pdfs.append(
                {
                    "filename": fname,
                    "kind": "pdf",
                    "mime_type": "application/pdf",
                    "data_url": f"data:application/pdf;base64,{b64}",
                }
            )
    return pdfs


async def prepare_multimodal_context(
    attachment_ids: Optional[List[str]],
    adapter: Any,
    settings: KernelSettings,
    local_only_locked: bool = False,
    will_use_cloud: bool = True,
    query: str = "",
    skip_local_vlm: bool = False,
) -> Dict[str, Any]:
    """Assemble document chunks, offline OCR text, vision image payloads, PDF binaries, and optional local-VLM brief."""
    if not attachment_ids:
        return {
            "records": [],
            "count": 0,
            "doc_context": "",
            "vision_images": [],
            "pdf_docs": [],
            "visual_brief": "",
            "summary_label": "",
            "history_tag": "",
            "sensory_notes": [],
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
            "pdf_docs": [],
            "visual_brief": "",
            "summary_label": "",
            "history_tag": "",
            "sensory_notes": [],
        }

    doc_sections: List[str] = []
    counts = {"image": 0, "document": 0, "video": 0, "audio": 0}
    names: List[str] = []
    sensory_notes: List[str] = []
    images_without_ocr = 0

    for rec in records:
        k = rec.get("kind", "document")
        counts[k] = counts.get(k, 0) + 1
        fname = str(rec.get("filename", "file"))
        names.append(fname)
        meta = rec.get("meta") or {}

        if k == "document":
            full_txt = get_attachment_full_text(rec).strip()
            if full_txt:
                pages_str = f" · {meta['pages']}页" if meta.get("pages") else ""
                method_str = f" · {meta['extract_method']}" if meta.get("extract_method") else ""
                selected_txt = retrieve_relevant_chunks(full_txt, query=query, max_chars=MAX_DOC_CONTEXT_CHARS)
                doc_sections.append(
                    f"### 📄 附件文档：{fname}（全文 {len(full_txt)} 字{pages_str}{method_str}）\n{selected_txt}"
                )
                sensory_notes.append(f"文档 {fname}: {meta.get('extract_method', 'parsed')} ({len(full_txt)}字)")
            else:
                hint = str(meta.get("extract_hint") or "可能为加密或扫描件 PDF")
                doc_sections.append(
                    f"### 📄 附件文档：{fname}（未能提取纯文本：{hint}，体积 {rec.get('size_bytes', 0)} bytes）"
                )
                sensory_notes.append(f"文档 {fname}: 提取失败 (0字)")
        elif k == "image":
            dim = f"{meta.get('width')}×{meta.get('height')}" if meta.get("width") and meta.get("height") else "未知分辨率"
            ocr_txt = get_attachment_full_text(rec).strip()
            if ocr_txt:
                eng = meta.get("ocr_engine", "offline_ocr")
                doc_sections.append(
                    f"### 🖼️ 附件图片：{fname}（{dim}，{rec.get('size_bytes', 0) // 1024} KB · {eng} 识别 {len(ocr_txt)} 字）\n"
                    f"【图片离线 OCR 识别文字】\n{ocr_txt[:4000]}"
                )
                sensory_notes.append(f"图片 {fname}: {eng} ({len(ocr_txt)}字)")
            else:
                images_without_ocr += 1
                doc_sections.append(f"### 🖼️ 附件图片：{fname}（{dim}，{rec.get('size_bytes', 0) // 1024} KB）")
        elif k == "video":
            dur = f"{meta.get('duration_sec')}s" if meta.get("duration_sec") else "未知时长"
            kfs = int(meta.get("keyframes_extracted") or 0)
            note = f" · {meta['note']}" if meta.get("note") else ""
            doc_sections.append(f"### 🎬 附件视频：{fname}（时长 {dur}，已抽取关键帧 {kfs} 帧{note}）")
            if kfs > 0:
                images_without_ocr += 1
        elif k == "audio":
            dur = f"{meta.get('duration_sec')}s" if meta.get("duration_sec") else "未知时长"
            doc_sections.append(f"### 🎵 附件音频：{fname}（时长 {dur}，{rec.get('size_bytes', 0) // 1024} KB）")

    vision_images = load_attachment_vision_images(records)
    pdf_docs = load_attachment_pdf_docs(records) if (will_use_cloud and not local_only_locked) else []
    visual_brief = ""

    # Only call local MLX VLM when images lack offline OCR text and local VLM isn't in cooldown
    if vision_images and images_without_ocr > 0 and will_use_cloud and not local_only_locked and not skip_local_vlm:
        try:
            vis_res = await adapter.call_local_mlx(
                prompt=(
                    f"用户上传了 {len(vision_images)} 张视觉内容（图片或视频关键帧）。"
                    "请用简洁、客观、高密度的中文逐项描述画面中的全部关键文字（OCR）、图表数值、结构特征与关键细节（不超过 500 字）："
                ),
                system_prompt="你是本地多模态视觉理解与 OCR 提纯助手，客观准确地提取视觉与文字信息，不臆测未出现的内容。",
                settings=settings,
                max_tokens=500,
                timeout_sec=30.0,
                images=vision_images,
            )
            if vis_res.ok and vis_res.content.strip():
                visual_brief = vis_res.content.strip()
                sensory_notes.append(f"本地视觉摘要完成 ({len(visual_brief)}字)")
            else:
                err_msg = vis_res.error or "本地视觉模型不可用"
                sensory_notes.append(f"本地视觉摘要跳过: {err_msg}")
                doc_sections.append(
                    f"> ⚠️ 说明：本地视觉预解析未完成（{err_msg}）；已将原图直接透传给支持视觉的模型节点。"
                )
        except Exception as exc:
            sensory_notes.append(f"本地视觉摘要异常: {type(exc).__name__}")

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
        "pdf_docs": pdf_docs,
        "visual_brief": visual_brief,
        "summary_label": summary_label,
        "history_tag": history_tag,
        "sensory_notes": sensory_notes,
    }
