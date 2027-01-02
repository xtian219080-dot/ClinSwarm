"""Universal Compute Node Adapter (Data-Driven Registry + Local Apple MLX + Google Vertex AI + `doctors.py`).

- Driven by `data/models_registry.json` (`kernel/registry.py`).
- Supports four native provider types seamlessly:
  1. `mlx_local`: Local Apple MLX OpenAI-compatible server (`http://127.0.0.1:8080/v1`),
     auto-discovering live `/v1/models` (e.g., MedGemma) and surfacing transparent errors.
  2. `vertex_ai`: Native Google Cloud Vertex AI via ADC (`google-auth` with `gcloud`
     fallback & 50-minute in-memory token cache), supporting both Gemini (`generateContent`,
     images/PDF multimodal + `usageMetadata`) and Claude (`rawPredict`, `"anthropic_version":
     "vertex-2023-10-16"`, images/PDF + `usage`).
  3. `doctors_py`: Reuses local `~/ClinSwarm/doctors.py:call_doctor` without touching `.env`,
     cleanly unpacking `(ok, text, usage)` 3-tuples.
  4. `openai_compat`: Zero-code custom OpenAI-compatible endpoints configured in the UI,
     resolving API keys strictly server-side from `.env` variable names.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from kernel.config import BASE_DIR, KernelSettings
from kernel.memory import assert_cloud_payload_clean, sanitize_for_cloud
from kernel.registry import (
    DEFAULT_VERTEX_LOCATION,
    DEFAULT_VERTEX_PROJECT,
    ComputeNodeSpec,
    estimate_cost_cny,
    get_node_spec,
    list_registry_nodes,
    resolve_api_key,
)

logger = logging.getLogger("helix.luma.adapter")

VERTEX_TOKEN_TTL_SEC = 50 * 60  # 50-minute in-memory Bearer token cache
VERTEX_ANTHROPIC_VERSION = "vertex-2023-10-16"
DEFAULT_CLOUD_MAX_TOKENS = 16384
DEFAULT_CLOUD_TIMEOUT_SEC = 120.0
SAFE_8K_CLOUD_PATTERNS = (
    "deepseek",
    "mimo",
    "kimi",
    "moonshot",
    "minimax",
)


def resolve_safe_cloud_max_tokens(
    node_id: str = "",
    model_id: str = "",
    requested: Optional[int] = None,
) -> int:
    """Resolve a safe high cloud `max_tokens` that avoids truncation AND prevents HTTP 400.

    - DeepSeek / MiMo / Kimi / MiniMax: default 8192, hard-capped at <= 8192 (DeepSeek rejects > 8192 with HTTP 400).
    - Mistral / Claude / GPT / Gemini flagships: default 16384 (with automatic 8192 retry on gateway 400/422).
    """
    key = f"{node_id or ''} {model_id or ''}".lower()
    is_8k_family = any(p in key for p in SAFE_8K_CLOUD_PATTERNS)
    cap = 8192 if is_8k_family else DEFAULT_CLOUD_MAX_TOKENS
    if requested is not None and int(requested) > 0:
        return min(int(requested), cap)
    return cap

# Runtime cache of model_id / node_id pairs discovered to reject `temperature` (e.g. HTTP 400 code 7003)
_NO_TEMPERATURE_MODELS: set[str] = set()

# Known reasoning model substrings that disallow custom `temperature`
_NO_TEMPERATURE_PATTERNS = (
    "astra",
    "gpt-5",
    "gpt-6",
    "o1-",
    "o1",
    "o3-",
    "o3",
    "o4-",
    "deepseek-reasoner",
)


def model_disallows_temperature(model_id: str = "", node_id: str = "") -> bool:
    """Return True if a reasoning model is known (statically or dynamically) to reject `temperature`."""
    mid = str(model_id or "").strip().lower()
    nid = str(node_id or "").strip().lower()
    if (mid and mid in _NO_TEMPERATURE_MODELS) or (nid and nid in _NO_TEMPERATURE_MODELS):
        return True
    for key in (mid, nid):
        if not key:
            continue
        if any(p in key for p in ("astra", "gpt-5", "gpt-6", "deepseek-reasoner", "o4-mini")):
            return True
        if key in ("o1", "o3", "o4") or key.startswith(("o1-", "o3-", "o4-")) or "/o1" in key or "/o3" in key or "/o4" in key:
            return True
    return False


def mark_model_no_temperature(model_id: str = "", node_id: str = "") -> None:
    """Remember in-process that a model/node rejects `temperature` so future calls omit it immediately."""
    for key in (str(model_id or "").strip().lower(), str(node_id or "").strip().lower()):
        if key:
            _NO_TEMPERATURE_MODELS.add(key)


def _is_temperature_unsupported_error(resp_text: str) -> bool:
    low = str(resp_text or "").lower()
    if "temperature" not in low:
        return False
    return any(
        cue in low
        for cue in (
            "unsupported parameter",
            "not supported",
            "unsupported_value",
            "cannot be set",
            "7003",
            "does not support",
            "invalid_request_error",
        )
    )


_INVALID_LITERAL_TEXTS = frozenset({"none", "null", "undefined"})


def is_valid_model_text(text: Any) -> bool:
    """Return True iff `text` is a non-empty string and not a literal 'None'/'null' sentinel."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    return stripped.lower() not in _INVALID_LITERAL_TEXTS


def _extract_content_blocks(raw_content: Any) -> str:
    """Safely extract text from string or Anthropic/multimodal list-of-blocks content.

    NEVER converts `None` into the literal string `"None"`.
    """
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: List[str] = []
        for item in raw_content:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    parts.append(s)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "").strip().lower()
                if btype in ("thinking", "reasoning", "redacted_thinking"):
                    continue
                txt = item.get("text")
                if txt is None and isinstance(item.get("content"), str):
                    txt = item.get("content")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n".join(parts).strip()
    return ""


def extract_openai_message_text(
    data: Any,
    *,
    node_id: str = "",
) -> Tuple[str, str]:
    """Extract clean assistant text from OpenAI-compat / Cloudflare / Anthropic JSON payload.

    Returns `(clean_text, diagnostic_hint)`.
    - Handles `content: null`, string `content`, and list-of-blocks `content`.
    - Logs `reasoning_content` / `thinking` if `content` is empty without converting `None` to `"None"`.
    """
    if not isinstance(data, dict):
        return "", f"unexpected_json_type={type(data).__name__}"

    msg: Dict[str, Any] = {}
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        raw_msg = choices[0].get("message")
        if isinstance(raw_msg, dict):
            msg = raw_msg
        elif isinstance(choices[0].get("text"), str):
            txt = (choices[0].get("text") or "").strip()
            return (txt if is_valid_model_text(txt) else ""), ""

    raw_content = msg.get("content") if msg else data.get("content")
    text = _extract_content_blocks(raw_content)

    # Check reasoning_content / thinking if main content is empty
    reasoning = msg.get("reasoning_content") or msg.get("thinking") or data.get("reasoning_content") or ""
    reasoning_hint = ""
    if not is_valid_model_text(text):
        if isinstance(reasoning, str) and reasoning.strip():
            logger.warning(
                "Node %s returned empty content with non-empty reasoning/thinking (%d chars): %s",
                node_id or "unknown",
                len(reasoning.strip()),
                reasoning.strip()[:160],
            )
            reasoning_hint = f"reasoning_only({len(reasoning.strip())} chars)"
        return "", reasoning_hint

    return text, ""

# Extra binary search paths for macOS GUI launches where Homebrew / Cloud SDK aren't on PATH
GCLOUD_SEARCH_CANDIDATES = (
    "/opt/homebrew/bin/gcloud",
    "/usr/local/bin/gcloud",
    "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
    "/usr/local/share/google-cloud-sdk/bin/gcloud",
    "/usr/bin/gcloud",
)


def find_gcloud_binary() -> Optional[str]:
    """Locate `gcloud` executable, probing common macOS GUI & Homebrew paths."""
    found = shutil.which("gcloud")
    if found and os.access(found, os.X_OK):
        return found
    home_candidates = (
        str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud"),
        str(Path.home() / ".local" / "bin" / "gcloud"),
    )
    for cand in (*GCLOUD_SEARCH_CANDIDATES, *home_candidates):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def resolve_vertex_publisher(spec: ComputeNodeSpec) -> str:
    """Resolve Vertex AI publisher (`google` vs `anthropic`) from spec or model_id."""
    pub = str(getattr(spec, "vertex_publisher", "auto") or "auto").strip().lower()
    if pub in ("google", "anthropic"):
        return pub
    mid = (spec.model_id or "").strip().lower()
    if "claude" in mid or "anthropic" in mid:
        return "anthropic"
    return "google"


def build_vertex_endpoint_url(project: str, location: str, publisher: str, model_id: str) -> str:
    """Build Vertex AI REST endpoint URL for `global` or regional locations."""
    proj = (project or DEFAULT_VERTEX_PROJECT).strip() or DEFAULT_VERTEX_PROJECT
    raw_loc = (location or DEFAULT_VERTEX_LOCATION).strip() or DEFAULT_VERTEX_LOCATION
    loc = "global" if raw_loc.lower() == "global" else raw_loc
    pub = (publisher or "google").strip().lower()
    mid = (model_id or ("claude-sonnet-5-6" if pub == "anthropic" else "gemini-helium")).strip()
    host = "https://aiplatform.googleapis.com" if loc == "global" else f"https://{loc}-aiplatform.googleapis.com"
    action = "rawPredict" if pub == "anthropic" else "generateContent"
    return f"{host}/v1/projects/{proj}/locations/{loc}/publishers/{pub}/models/{mid}:{action}"


def _parse_data_url(data_url: str) -> Optional[Tuple[str, str]]:
    """Parse `data:<mime>;base64,<payload>` into `(mime_type, base64_str)`."""
    raw = str(data_url or "").strip()
    if not raw.startswith("data:") or ";base64," not in raw:
        return None
    header, b64_part = raw.split(";base64,", 1)
    mime = header[5:].strip().lower()
    b64 = b64_part.strip()
    if not mime or not b64:
        return None
    return mime, b64


class VertexTokenManager:
    """Thread-safe ADC Bearer token provider with 50-minute in-memory cache.

    Resolution order:
    1. `google.auth.default()` + `google.auth.transport.requests.Request()`
    2. Local `gcloud auth application-default print-access-token` (probing macOS GUI PATHs)
    """

    def __init__(self, ttl_sec: float = VERTEX_TOKEN_TTL_SEC) -> None:
        self.ttl_sec = float(ttl_sec)
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._expires_at: float = 0.0
        self._source: str = ""

    def clear_cache(self) -> None:
        with self._lock:
            self._token = None
            self._expires_at = 0.0
            self._source = ""

    def has_local_adc_hint(self) -> Tuple[bool, str]:
        """Fast non-blocking check indicating whether local ADC credentials are present."""
        with self._lock:
            if self._token and time.time() < self._expires_at:
                return True, f"ADC 令牌已缓存 ({self._source})"
        env_cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        if env_cred and Path(env_cred).exists():
            return True, "已检测到 GOOGLE_APPLICATION_CREDENTIALS"
        adc_default = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        if adc_default.exists():
            return True, "已检测到本地 gcloud ADC 凭据"
        if find_gcloud_binary():
            return False, "已检测到 gcloud CLI，请先在终端执行 gcloud auth application-default login"
        return False, "未检测到本地 ADC 凭据（请在终端执行 gcloud auth application-default login）"

    def _fetch_via_google_auth(self) -> Optional[str]:
        import google.auth  # type: ignore
        import google.auth.transport.requests  # type: ignore

        creds, _project = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        tok = getattr(creds, "token", None)
        return str(tok).strip() if tok else None

    def _fetch_via_gcloud_cli(self) -> str:
        gcloud_bin = find_gcloud_binary()
        if not gcloud_bin:
            raise RuntimeError(
                "未找到 google-auth 库且本机未检测到 gcloud CLI（已探测 PATH、/opt/homebrew/bin/gcloud、/usr/local/bin/gcloud）。"
                "请安装 Google Cloud SDK 并执行 `gcloud auth application-default login`。"
            )
        env = dict(os.environ)
        extra_paths = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = f"{extra_paths}:{env.get('PATH', '')}" if env.get("PATH") else extra_paths
        proc = subprocess.run(
            [gcloud_bin, "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:220]
            raise RuntimeError(
                f"gcloud ADC 获取令牌失败 (exit={proc.returncode}): {err or '请先执行 gcloud auth application-default login'}"
            )
        token = (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""
        if not token:
            raise RuntimeError("gcloud 返回了空的 Access Token，请重新执行 `gcloud auth application-default login`。")
        return token

    def get_token_sync(self, force_refresh: bool = False) -> Tuple[str, str]:
        now = time.time()
        with self._lock:
            if not force_refresh and self._token and now < self._expires_at:
                return self._token, self._source

            google_err: Optional[str] = None
            try:
                tok = self._fetch_via_google_auth()
                if tok:
                    self._token = tok
                    self._source = "google-auth"
                    self._expires_at = time.time() + self.ttl_sec
                    return self._token, self._source
            except Exception as exc:
                google_err = f"{type(exc).__name__}: {exc}"

            try:
                tok = self._fetch_via_gcloud_cli()
                self._token = tok
                self._source = "gcloud-cli"
                self._expires_at = time.time() + self.ttl_sec
                return self._token, self._source
            except Exception as cli_exc:
                detail = str(cli_exc)
                if google_err:
                    detail = f"{detail}（google-auth 回退原因: {google_err[:120]}）"
                raise RuntimeError(detail) from cli_exc

    async def get_token(self, force_refresh: bool = False) -> Tuple[str, str]:
        return await asyncio.to_thread(self.get_token_sync, force_refresh)


# Conservative CNY per 1K tokens fallback when registry pricing is unavailable
MODEL_PRICE_CNY_PER_1K: Dict[str, float] = {
    "local_mlx": 0.0,
    "vertex_gemini": 0.015,
    "vertex_claude_sonnet": 0.045,
    "vertex_claude_opus": 0.090,
    "vertex_claude_fable": 0.045,
    "deepseek": 0.0020,
    "mimo": 0.0012,
    "kimi": 0.0035,
    "mistral": 0.0025,
    "minimax": 0.0028,
}

NODE_LABELS: Dict[str, Dict[str, str]] = {
    "local_mlx": {"name": "本地大脑 MLX", "provider": "Apple MLX (MedGemma/Qwen)", "tier": "local"},
    "vertex_gemini": {"name": "Vertex Gemini (Helium)", "provider": "Google Vertex AI (Gemini)", "tier": "cloud"},
    "vertex_claude_sonnet": {"name": "Vertex Claude Sonnet", "provider": "Google Vertex AI (Claude)", "tier": "cloud"},
    "vertex_claude_opus": {"name": "Vertex Claude Opus", "provider": "Google Vertex AI (Claude)", "tier": "cloud"},
    "vertex_claude_fable": {"name": "Vertex Claude Fable", "provider": "Google Vertex AI (Claude)", "tier": "cloud"},
    "deepseek": {"name": "DeepSeek", "provider": "DeepSeek API", "tier": "cloud"},
    "mimo": {"name": "MiMo", "provider": "Xiaomi MiMo API", "tier": "cloud"},
    "kimi": {"name": "Kimi", "provider": "Moonshot API", "tier": "cloud"},
    "mistral": {"name": "Mistral", "provider": "Mistral API", "tier": "cloud"},
    "minimax": {"name": "MiniMax", "provider": "MiniMax API", "tier": "cloud"},
}


@dataclass
class NodeCallResult:
    node_id: str
    content: str
    latency_ms: int
    cost_cny: float
    ok: bool
    degraded: bool = False
    error: Optional[str] = None
    tokens_est: int = 0
    model_used: Optional[str] = None
    finish_reason: str = ""
    truncated: bool = False


class DoctorsAdapter:
    def __init__(self) -> None:
        self._call_doctor_fn: Optional[Callable[..., Any]] = None
        self._doctors_loaded: bool = False
        self._doctors_error: Optional[str] = None
        self.vertex_auth = VertexTokenManager()
        self._local_mlx_semaphores: Dict[int, asyncio.Semaphore] = {}
        self._load_env_files()
        self._load_doctors_module()

    def _get_local_mlx_semaphore(self) -> asyncio.Semaphore:
        """Strictly cap local MLX (127.0.0.1:8080) physical concurrency to 1 per event loop."""
        loop = asyncio.get_running_loop()
        key = id(loop)
        sem = self._local_mlx_semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(1)
            self._local_mlx_semaphores[key] = sem
        return sem

    def _load_env_files(self) -> None:
        """Passively load `.env` from ~/ClinSwarm or workspace root without modifying it."""
        user_dir = Path(os.environ.get("HELIX_LUMA_USER_DIR", str(Path.home() / "ClinSwarm")))
        for env_path in (user_dir / ".env", BASE_DIR / ".env", Path.cwd() / ".env"):
            if env_path.exists():
                try:
                    from dotenv import load_dotenv

                    load_dotenv(dotenv_path=env_path, override=False)
                except Exception:
                    pass

    def _load_doctors_module(self) -> None:
        """Dynamically import local `doctors.py` if present in ~/ClinSwarm, BASE_DIR, or CWD."""
        user_dir = Path(os.environ.get("HELIX_LUMA_USER_DIR", str(Path.home() / "ClinSwarm")))
        candidates = [
            user_dir / "doctors.py",
            BASE_DIR / "doctors.py",
            Path.cwd() / "doctors.py",
        ]
        for path in candidates:
            if path.exists():
                try:
                    if str(path.parent) not in sys.path:
                        sys.path.insert(0, str(path.parent))
                    spec = importlib.util.spec_from_file_location("doctors", str(path))
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        fn = getattr(mod, "call_doctor", None)
                        if callable(fn):
                            self._call_doctor_fn = fn
                            self._doctors_loaded = True
                            self._doctors_error = None
                            return
                except Exception as exc:
                    self._doctors_error = f"doctors.py 加载异常: {type(exc).__name__}: {exc}"
                    logger.warning(self._doctors_error)
                    return
        self._doctors_loaded = False
        self._doctors_error = "未检测到本地 doctors.py（已启用离线沙盒模拟模式）"

    @property
    def doctors_available(self) -> bool:
        return self._doctors_loaded and self._call_doctor_fn is not None

    def get_display_name(self, node_id: str) -> str:
        spec = get_node_spec(node_id)
        if spec:
            return spec.display_name
        return NODE_LABELS.get(node_id, {}).get("name", node_id)

    async def probe_mlx(self, base_url: str) -> Dict[str, Any]:
        """Probe local Apple MLX server with trust_env=False (bypass proxy) and transparent errors."""
        url = base_url.rstrip("/") + "/models"
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                resp = await client.get(url)
                latency = int((time.perf_counter() - t0) * 1000)
                if resp.status_code == 200:
                    data = resp.json()
                    models = [str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
                    return {
                        "online": True,
                        "latency_ms": latency,
                        "models": models,
                        "active_model": models[0] if models else "",
                        "error_detail": None,
                        "message": f"Apple MLX 在线 ({latency}ms" + (f" · {models[0]}" if models else "") + ")",
                    }
                detail = f"HTTP {resp.status_code}: {resp.text[:160]}"
                logger.warning("MLX probe non-200 at %s: %s", url, detail)
                return {
                    "online": False,
                    "latency_ms": None,
                    "models": [],
                    "active_model": "",
                    "error_detail": detail,
                    "message": f"本地 MLX 返回异常 ({detail})",
                }
        except httpx.ConnectError as exc:
            detail = f"连接被拒绝 ({url}): {exc}"
            logger.info("MLX offline: %s", detail)
            return {
                "online": False,
                "latency_ms": None,
                "models": [],
                "active_model": "",
                "error_detail": detail,
                "message": "本地 MLX 未启动（连接 127.0.0.1:8080 被拒绝）",
            }
        except httpx.TimeoutException as exc:
            detail = f"探测超时 (>3s, {url}): {exc}"
            logger.warning("MLX probe timeout: %s", detail)
            return {
                "online": False,
                "latency_ms": None,
                "models": [],
                "active_model": "",
                "error_detail": detail,
                "message": "本地 MLX 响应超时 (>3s)",
            }
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logger.warning("MLX probe error: %s", detail)
            return {
                "online": False,
                "latency_ms": None,
                "models": [],
                "active_model": "",
                "error_detail": detail,
                "message": f"本地 MLX 探测异常 ({detail})",
            }

    async def get_nodes_status(self, settings: KernelSettings) -> Dict[str, Any]:
        reg_nodes = list_registry_nodes()
        mlx_spec = next((n for n in reg_nodes if n.id == "local_mlx"), None)
        mlx_url = (mlx_spec.base_url if mlx_spec and mlx_spec.base_url else settings.mlx_base_url)
        mlx_info = await self.probe_mlx(mlx_url)

        nodes: Dict[str, Any] = {}
        for spec in reg_nodes:
            enabled = settings.enabled_nodes.get(spec.id, spec.enabled)
            if spec.provider_type == "mlx_local":
                nodes[spec.id] = {
                    "id": spec.id,
                    "name": spec.display_name,
                    "provider": "Apple MLX Local",
                    "provider_type": spec.provider_type,
                    "tier": "local",
                    "base_url": mlx_url,
                    "model_id": spec.model_id or mlx_info.get("active_model", ""),
                    "available_models": mlx_info.get("models", []),
                    "api_key_env": "",
                    "key_configured": True,
                    "enabled": enabled,
                    "online": mlx_info["online"],
                    "error_detail": mlx_info.get("error_detail"),
                    "status_text": mlx_info["message"],
                    "price_in_per_1m": 0.0,
                    "price_out_per_1m": 0.0,
                    "role_tags": spec.role_tags,
                }
            elif spec.provider_type == "vertex_ai":
                adc_ok, adc_hint = self.vertex_auth.has_local_adc_hint()
                pub = resolve_vertex_publisher(spec)
                proj = (spec.vertex_project or settings.vertex_project_id or DEFAULT_VERTEX_PROJECT).strip()
                loc = (spec.vertex_location or settings.vertex_location or DEFAULT_VERTEX_LOCATION).strip()
                nodes[spec.id] = {
                    "id": spec.id,
                    "name": spec.display_name,
                    "provider": "Google Vertex AI (Claude)" if pub == "anthropic" else "Google Vertex AI (Gemini)",
                    "provider_type": spec.provider_type,
                    "tier": "cloud",
                    "base_url": build_vertex_endpoint_url(proj, loc, pub, spec.model_id),
                    "model_id": spec.model_id,
                    "vertex_project": proj,
                    "vertex_location": loc,
                    "vertex_publisher": pub,
                    "api_key_env": "",
                    "key_configured": adc_ok,
                    "enabled": enabled,
                    "online": adc_ok,
                    "status_text": f"{adc_hint} · {proj}/{loc}",
                    "price_in_per_1m": spec.price_in_per_1m,
                    "price_out_per_1m": spec.price_out_per_1m,
                    "role_tags": spec.role_tags,
                }
            elif spec.provider_type == "doctors_py":
                key_ok = bool(resolve_api_key(spec.api_key_env)) if spec.api_key_env else self.doctors_available
                nodes[spec.id] = {
                    "id": spec.id,
                    "name": spec.display_name,
                    "provider": "doctors.py",
                    "provider_type": spec.provider_type,
                    "tier": "cloud",
                    "base_url": spec.base_url,
                    "model_id": spec.model_id,
                    "api_key_env": spec.api_key_env,
                    "key_configured": key_ok or self.doctors_available,
                    "enabled": enabled,
                    "online": self.doctors_available,
                    "status_text": "doctors.py 已连通"
                    if self.doctors_available
                    else "沙盒演示模式（放回 ~/ClinSwarm/ 自动接入 doctors.py）",
                    "price_in_per_1m": spec.price_in_per_1m,
                    "price_out_per_1m": spec.price_out_per_1m,
                    "role_tags": spec.role_tags,
                }
            else:
                key_ok = bool(resolve_api_key(spec.api_key_env))
                nodes[spec.id] = {
                    "id": spec.id,
                    "name": spec.display_name,
                    "provider": "OpenAI 兼容 API",
                    "provider_type": spec.provider_type,
                    "tier": "cloud",
                    "base_url": spec.base_url,
                    "model_id": spec.model_id,
                    "api_key_env": spec.api_key_env,
                    "key_configured": key_ok,
                    "enabled": enabled,
                    "online": bool(spec.base_url and key_ok),
                    "status_text": (
                        f"已配置 ({spec.api_key_env})"
                        if (spec.base_url and key_ok)
                        else f"未检测到环境变量 {spec.api_key_env or '(未设置)'}"
                    ),
                    "price_in_per_1m": spec.price_in_per_1m,
                    "price_out_per_1m": spec.price_out_per_1m,
                    "role_tags": spec.role_tags,
                }
        return {
            "doctors_loaded": self.doctors_available,
            "doctors_note": self._doctors_error,
            "mlx": mlx_info,
            "nodes": nodes,
        }

    async def test_node_connectivity(self, node_id: str, settings: KernelSettings) -> Dict[str, Any]:
        """Run a lightweight connectivity check for a registered compute node."""
        spec = get_node_spec(node_id)
        if not spec:
            return {"ok": False, "node_id": node_id, "message": f"未在注册表中找到节点: {node_id}"}
        if spec.provider_type == "mlx_local":
            base = spec.base_url or settings.mlx_base_url
            probe = await self.probe_mlx(base)
            return {
                "ok": probe["online"],
                "node_id": node_id,
                "latency_ms": probe["latency_ms"],
                "models": probe["models"],
                "message": probe["message"],
                "error_detail": probe.get("error_detail"),
            }
        if spec.provider_type == "vertex_ai":
            pub = resolve_vertex_publisher(spec)
            proj = (spec.vertex_project or settings.vertex_project_id or DEFAULT_VERTEX_PROJECT).strip()
            loc = (spec.vertex_location or settings.vertex_location or DEFAULT_VERTEX_LOCATION).strip()
            url = build_vertex_endpoint_url(proj, loc, pub, spec.model_id)
            proxy_url = (settings.vertex_proxy_url or "").strip()
            try:
                _tok, auth_source = await self.vertex_auth.get_token(force_refresh=True)
            except Exception as exc:
                return {
                    "ok": False,
                    "node_id": node_id,
                    "provider_type": "vertex_ai",
                    "project": proj,
                    "location": loc,
                    "publisher": pub,
                    "model_id": spec.model_id,
                    "proxy_used": proxy_url or "system_env",
                    "message": f"ADC 鉴权失败：{exc}",
                    "error_detail": str(exc),
                }
            res = await self._call_vertex_ai(
                spec=spec,
                prompt="Reply OK",
                system_prompt="Reply only OK.",
                settings=settings,
                timeout=20.0,
                max_tokens=512,
            )
            return {
                "ok": res.ok,
                "node_id": node_id,
                "provider_type": "vertex_ai",
                "auth_source": auth_source,
                "project": proj,
                "location": loc,
                "publisher": pub,
                "model_id": spec.model_id,
                "endpoint": url,
                "proxy_used": proxy_url or "system_env",
                "latency_ms": res.latency_ms,
                "tokens_est": res.tokens_est,
                "message": (
                    f"Vertex AI 体检通过 ({res.latency_ms}ms · {auth_source} · {proj}/{loc} · {spec.model_id})"
                    if res.ok
                    else f"Vertex AI 连通失败 ({auth_source} · {proj}/{loc}): {res.error}"
                ),
                "error_detail": res.error,
            }
        if spec.provider_type == "doctors_py":
            if not self.doctors_available:
                return {"ok": False, "node_id": node_id, "message": self._doctors_error or "doctors.py 未加载"}
            res = await self.call_cloud_node(node_id, "回复 OK", "只回复 OK", settings, timeout_sec=10.0)
            return {
                "ok": res.ok,
                "node_id": node_id,
                "latency_ms": res.latency_ms,
                "message": f"连通成功 ({res.latency_ms}ms)" if res.ok else f"调用失败: {res.error}",
            }
        # openai_compat
        api_key = resolve_api_key(spec.api_key_env)
        if not spec.base_url:
            return {"ok": False, "node_id": node_id, "message": "缺少 base_url"}
        if not api_key:
            return {"ok": False, "node_id": node_id, "message": f"环境变量 {spec.api_key_env} 未在 .env 中设置"}
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=8.0, trust_env=True) as client:
                resp = await client.post(
                    spec.base_url.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": spec.model_id,
                        "messages": [{"role": "user", "content": "Reply OK"}],
                        "max_tokens": 8,
                    },
                )
                latency = int((time.perf_counter() - t0) * 1000)
                if resp.status_code == 200:
                    return {"ok": True, "node_id": node_id, "latency_ms": latency, "message": f"连通成功 ({latency}ms)"}
                return {
                    "ok": False,
                    "node_id": node_id,
                    "latency_ms": latency,
                    "message": f"HTTP {resp.status_code}: {resp.text[:160]}",
                }
        except Exception as exc:
            return {"ok": False, "node_id": node_id, "message": f"{type(exc).__name__}: {exc}"}

    async def call_local_mlx(
        self,
        prompt: str,
        system_prompt: str,
        settings: KernelSettings,
        timeout_sec: Optional[float] = None,
        max_tokens: int = 768,
        node_id: str = "local_mlx",
        history_messages: Optional[List[Dict[str, str]]] = None,
        images: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        t0 = time.perf_counter()
        spec = get_node_spec(node_id) or get_node_spec("local_mlx")
        base = (spec.base_url if spec and spec.base_url else settings.mlx_base_url).rstrip("/")
        url = base + "/chat/completions"

        # Auto-discover live models from /v1/models with trust_env=False
        mlx_probe = await self.probe_mlx(base)
        if not mlx_probe.get("online"):
            err_detail = mlx_probe.get("error_detail") or mlx_probe.get("message") or "本地 MLX 离线"
            fallback_text = f"【本地 MLX 离线平滑降级】{err_detail}"
            return NodeCallResult(
                node_id=node_id,
                content=fallback_text,
                latency_ms=0,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_detail,
                tokens_est=0,
            )

        live_models: List[str] = mlx_probe.get("models") or []
        preferred = (spec.model_id if spec and spec.model_id else "").strip()
        if preferred and (not live_models or preferred in live_models):
            active_model = preferred
        elif preferred and live_models:
            # Fuzzy match (e.g., "medgemma" matching "mlx-community/medgemma-4b-it-4bit")
            fuzzy = next((m for m in live_models if preferred.lower() in m.lower()), None)
            active_model = fuzzy or str(live_models[0])
            if not fuzzy:
                logger.warning(
                    "Configured MLX model '%s' not found in live models %s; auto-switching to '%s'",
                    preferred,
                    live_models,
                    active_model,
                )
        elif live_models:
            active_model = str(live_models[0])
        else:
            active_model = settings.mlx_model

        base_messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history_messages:
            for msg in history_messages:
                role = str(msg.get("role", "")).strip()
                content = str(msg.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    base_messages.append({"role": role, "content": content})

        valid_images = [
            img for img in (images or []) if isinstance(img, dict) and str(img.get("data_url", "")).startswith("data:image/")
        ]
        if valid_images:
            content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in valid_images[:4]:
                content_parts.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
            messages = base_messages + [{"role": "user", "content": content_parts}]
        else:
            messages = base_messages + [{"role": "user", "content": prompt}]

        effective_max_tokens = max(64, min(int(max_tokens or 768), 1024))
        effective_temp = round(max(0.0, min(1.5, float(temperature))), 2) if temperature is not None else 0.3
        payload: Dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            # Strict local concurrency=1 semaphore + 90s ceiling + trust_env=False (bypass system proxy on 127.0.0.1)
            async with self._get_local_mlx_semaphore():
                async with httpx.AsyncClient(timeout=timeout_sec or 90.0, trust_env=False) as client:
                    resp = await client.post(url, json=payload)
                    # Graceful retry without chat_template_kwargs ONLY if a legacy local server rejects it
                    if resp.status_code in (400, 422) and "chat_template_kwargs" in (resp.text or ""):
                        compat_payload = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
                        resp = await client.post(url, json=compat_payload)
                        payload = compat_payload
                    # Graceful fallback to text-only if local MLX server is running a text-only checkpoint
                    if resp.status_code in (400, 422) and valid_images:
                        logger.info("Local MLX model %s rejected multimodal payload (%s); falling back to text-only", active_model, resp.status_code)
                        text_only_payload = dict(payload)
                        text_only_payload["messages"] = base_messages + [{"role": "user", "content": prompt}]
                        resp = await client.post(url, json=text_only_payload)
                    if resp.status_code != 200:
                        err_detail = f"MLX HTTP {resp.status_code} (model={active_model}): {resp.text[:400]}"
                        logger.error(err_detail)
                        try:
                            from kernel.brain_topology import record_node_health
                            record_node_health(node_id, ok=False, latency_ms=int((time.perf_counter() - t0) * 1000), error=err_detail)
                        except Exception:
                            pass
                        return NodeCallResult(
                            node_id=node_id,
                            content="",
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            cost_cny=0.0,
                            ok=False,
                            degraded=True,
                            error=err_detail,
                            tokens_est=0,
                            model_used=active_model,
                        )
                    data = resp.json()
                    raw_text, diag_hint = extract_openai_message_text(data, node_id=node_id)
                    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip() or raw_text.strip()
                    latency = int((time.perf_counter() - t0) * 1000)
                    if not is_valid_model_text(text):
                        raw_body = (resp.text or json.dumps(data, ensure_ascii=False))[:400]
                        err_detail = f"本地 MLX 返回空/无效内容 (HTTP {resp.status_code}{', ' + diag_hint if diag_hint else ''}): {raw_body}"
                        logger.warning(err_detail)
                        try:
                            from kernel.brain_topology import record_node_health
                            record_node_health(node_id, ok=False, latency_ms=latency, error=err_detail[:220])
                        except Exception:
                            pass
                        return NodeCallResult(
                            node_id=node_id,
                            content="",
                            latency_ms=latency,
                            cost_cny=0.0,
                            ok=False,
                            degraded=True,
                            error=err_detail,
                            tokens_est=0,
                            model_used=active_model,
                        )
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    tokens = int(usage.get("total_tokens") or max(1, (len(prompt) + len(text)) // 3))
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(node_id, ok=True, latency_ms=latency)
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=node_id,
                        content=text.strip(),
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=True,
                        tokens_est=tokens,
                        model_used=active_model,
                    )
        except httpx.TimeoutException as exc:
            err_detail = f"本地 MLX 推理超时 (>{int(timeout_sec or 90)}s, model={active_model}): {exc}"
            logger.error(err_detail)
            lat_ms = int((time.perf_counter() - t0) * 1000)
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(node_id, ok=False, latency_ms=lat_ms, error=err_detail)
            except Exception:
                pass
            return NodeCallResult(
                node_id=node_id,
                content="",
                latency_ms=lat_ms,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_detail,
                tokens_est=0,
                model_used=active_model,
            )
        except Exception as exc:
            err_detail = f"本地 MLX 调用异常 ({type(exc).__name__}, model={active_model}): {exc}"
            logger.error(err_detail)
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(node_id, ok=False, latency_ms=0, error=err_detail)
            except Exception:
                pass
            return NodeCallResult(
                node_id=node_id,
                content="",
                latency_ms=0,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_detail,
                tokens_est=0,
                model_used=active_model,
            )

    async def call_cloud_node(
        self,
        node_id: str,
        prompt: str,
        system_prompt: str,
        settings: KernelSettings,
        timeout_sec: Optional[float] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        """Dispatch to cloud model via `vertex_ai`, `openai_compat`, or `doctors.py:call_doctor` with strict BBB check."""
        # Hard BBB enforcement right before leaving the process
        safe_prompt, _ = sanitize_for_cloud(prompt, strict_reject=False)
        safe_sys, _ = sanitize_for_cloud(system_prompt, strict_reject=False)
        assert_cloud_payload_clean(safe_prompt)
        assert_cloud_payload_clean(safe_sys)

        safe_history: List[Dict[str, str]] = []
        history_chars = 0
        if history_messages:
            for msg in history_messages:
                role = (msg.get("role") or "").strip()
                raw_content = _extract_content_blocks(msg.get("content"))
                if role in ("user", "assistant") and is_valid_model_text(raw_content):
                    safe_c, _ = sanitize_for_cloud(raw_content, strict_reject=False)
                    assert_cloud_payload_clean(safe_c)
                    safe_history.append({"role": role, "content": safe_c})
                    history_chars += len(safe_c)

        spec = get_node_spec(node_id)
        t0 = time.perf_counter()
        effective_max_tokens = resolve_safe_cloud_max_tokens(
            node_id=node_id,
            model_id=spec.model_id if spec else "",
            requested=max_tokens,
        )
        if timeout_sec is not None:
            timeout = float(timeout_sec)
        else:
            base_timeout = float(getattr(settings, "node_timeout_sec", DEFAULT_CLOUD_TIMEOUT_SEC) or DEFAULT_CLOUD_TIMEOUT_SEC)
            nid_low = (node_id or "").strip().lower()
            is_cf_flagship = nid_low in ("cf_opus", "cf_astra") or (
                spec is not None and any(k in f"{spec.display_name} {spec.model_id}".lower() for k in ("astra", "gpt-6.3", "opus"))
            )
            timeout = max(base_timeout, DEFAULT_CLOUD_TIMEOUT_SEC) if is_cf_flagship else base_timeout

        # Path 0: Native Google Cloud Vertex AI (Gemini generateContent / Claude rawPredict)
        if spec and spec.provider_type == "vertex_ai":
            return await self._call_vertex_ai(
                spec=spec,
                prompt=safe_prompt,
                system_prompt=safe_sys,
                settings=settings,
                timeout=timeout,
                history_messages=safe_history,
                images=images,
                documents=documents,
                max_tokens=effective_max_tokens,
                temperature=temperature,
            )

        # Path 1: Custom OpenAI-compatible provider registered in models_registry.json
        if spec and spec.provider_type == "openai_compat":
            return await self._call_openai_compat(
                spec,
                safe_prompt,
                safe_sys,
                timeout,
                history_messages=safe_history,
                images=images,
                max_tokens=effective_max_tokens,
                temperature=temperature,
            )

        # Path 1.5: For doctors_py nodes (e.g. Mistral/DeepSeek/Kimi) with direct OpenAI-compat URL & API key,
        # if local `doctors.py:call_doctor` does NOT accept `max_tokens` (risking small hardcoded truncation),
        # call `_call_openai_compat` directly so safe 8192/16384 max_tokens & finish_reason=="length" work natively.
        if spec and spec.provider_type == "doctors_py" and spec.base_url and resolve_api_key(spec.api_key_env):
            doctors_accepts_max_tokens = False
            if self.doctors_available and self._call_doctor_fn is not None:
                try:
                    sig = inspect.signature(self._call_doctor_fn)
                    doctors_accepts_max_tokens = (
                        "max_tokens" in sig.parameters
                        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    )
                except Exception:
                    doctors_accepts_max_tokens = False
            if not doctors_accepts_max_tokens:
                return await self._call_openai_compat(
                    spec,
                    safe_prompt,
                    safe_sys,
                    timeout,
                    history_messages=safe_history,
                    images=images,
                    max_tokens=effective_max_tokens,
                    temperature=temperature,
                )

        # Path 2: Local `doctors.py:call_doctor`
        if self.doctors_available and self._call_doctor_fn is not None:
            try:
                ok_flag, text, usage = await asyncio.wait_for(
                    self._invoke_call_doctor(
                        node_id,
                        safe_prompt,
                        safe_sys,
                        history_messages=safe_history,
                        max_tokens=effective_max_tokens,
                    ),
                    timeout=timeout,
                )
                latency = int((time.perf_counter() - t0) * 1000)
                tokens, cost = self._compute_usage_cost(
                    node_id=node_id,
                    usage=usage,
                    prompt_len=len(safe_prompt) + len(safe_sys) + history_chars,
                    reply_len=len(text),
                    spec=spec,
                )
                if not ok_flag:
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(node_id, ok=False, latency_ms=latency, error=text.strip() or "云端模型返回失败")
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=node_id,
                        content="",
                        latency_ms=latency,
                        cost_cny=cost,
                        ok=False,
                        degraded=True,
                        error=text.strip() or "云端模型返回失败",
                        tokens_est=tokens,
                        model_used=spec.model_id if spec else node_id,
                    )
                try:
                    from kernel.brain_topology import record_node_health
                    record_node_health(node_id, ok=True, latency_ms=latency)
                except Exception:
                    pass
                return NodeCallResult(
                    node_id=node_id,
                    content=text.strip(),
                    latency_ms=latency,
                    cost_cny=cost,
                    ok=True,
                    tokens_est=tokens,
                    model_used=spec.model_id if spec else node_id,
                )
            except asyncio.TimeoutError:
                latency = int((time.perf_counter() - t0) * 1000)
                try:
                    from kernel.brain_topology import record_node_health
                    record_node_health(node_id, ok=False, latency_ms=latency, error=f"节点超时（>{timeout:.0f}s）")
                except Exception:
                    pass
                return NodeCallResult(
                    node_id=node_id,
                    content="",
                    latency_ms=latency,
                    cost_cny=0.0,
                    ok=False,
                    degraded=True,
                    error=f"节点超时（>{timeout:.0f}s），已自动降级",
                )
            except Exception as exc:
                latency = int((time.perf_counter() - t0) * 1000)
                return NodeCallResult(
                    node_id=node_id,
                    content="",
                    latency_ms=latency,
                    cost_cny=0.0,
                    ok=False,
                    degraded=True,
                    error=f"云端调用异常: {type(exc).__name__}: {exc}",
                )

        # Path 3: Graceful sandbox simulation when `doctors.py` is not present (CI / fresh clone)
        simulated_delays = {
            "deepseek": 0.35,
            "mimo": 0.28,
            "kimi": 0.45,
            "mistral": 0.40,
            "minimax": 0.38,
        }
        await asyncio.sleep(simulated_delays.get(node_id, 0.35))
        latency = int((time.perf_counter() - t0) * 1000)
        demo_reply = self._build_sandbox_reply(node_id, safe_prompt)
        tokens = max(180, (len(safe_prompt) + history_chars + len(demo_reply)) // 2)
        cost = round((tokens / 1000.0) * MODEL_PRICE_CNY_PER_1K.get(node_id, 0.002), 6)
        return NodeCallResult(
            node_id=node_id,
            content=demo_reply,
            latency_ms=latency,
            cost_cny=cost,
            ok=True,
            degraded=False,
            tokens_est=tokens,
            model_used=spec.model_id if spec else node_id,
        )

    async def _call_openai_compat(
        self,
        spec: ComputeNodeSpec,
        prompt: str,
        system_prompt: str,
        timeout: float,
        history_messages: Optional[List[Dict[str, str]]] = None,
        images: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        t0 = time.perf_counter()
        api_key = resolve_api_key(spec.api_key_env)
        if not spec.base_url or not api_key:
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=0,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=f"未配置 base_url 或环境变量 {spec.api_key_env}",
                model_used=spec.model_id,
            )
        url = spec.base_url.rstrip("/") + "/chat/completions"
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        history_chars = 0
        if history_messages:
            for m in history_messages:
                messages.append({"role": m["role"], "content": m["content"]})
                history_chars += len(m["content"])

        valid_images = [
            img for img in (images or []) if isinstance(img, dict) and str(img.get("data_url", "")).startswith("data:image/")
        ]
        if valid_images:
            user_blocks: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in valid_images[:4]:
                user_blocks.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
            messages.append({"role": "user", "content": user_blocks})
        else:
            messages.append({"role": "user", "content": prompt})

        effective_max_tokens = resolve_safe_cloud_max_tokens(
            node_id=spec.id,
            model_id=spec.model_id,
            requested=max_tokens,
        )
        effective_temp = round(max(0.0, min(1.5, float(temperature))), 2) if temperature is not None else 0.4
        effective_read_timeout = float(timeout or DEFAULT_CLOUD_TIMEOUT_SEC)
        http_timeout = httpx.Timeout(connect=45.0, read=effective_read_timeout, write=60.0, pool=30.0)
        omit_temp = model_disallows_temperature(spec.model_id, spec.id)
        payload: Dict[str, Any] = {
            "model": spec.model_id,
            "messages": messages,
            "max_tokens": effective_max_tokens,
        }
        if not omit_temp:
            payload["temperature"] = effective_temp

        try:
            async with httpx.AsyncClient(timeout=http_timeout) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                # Automatic compatibility retry: strip `temperature` if reasoning model rejects it (e.g. HTTP 400 code 7003)
                if (
                    resp.status_code in (400, 422)
                    and "temperature" in payload
                    and _is_temperature_unsupported_error(resp.text)
                ):
                    mark_model_no_temperature(spec.model_id, spec.id)
                    payload = dict(payload)
                    payload.pop("temperature", None)
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                # Graceful fallback to text-only if cloud endpoint rejects multimodal image blocks
                if resp.status_code in (400, 422) and valid_images:
                    text_messages = list(messages[:-1]) + [{"role": "user", "content": prompt}]
                    text_payload: Dict[str, Any] = {
                        "model": spec.model_id,
                        "messages": text_messages,
                        "max_tokens": effective_max_tokens,
                    }
                    if not model_disallows_temperature(spec.model_id, spec.id) and "temperature" in payload:
                        text_payload["temperature"] = effective_temp
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=text_payload,
                    )
                    if (
                        resp.status_code in (400, 422)
                        and "temperature" in text_payload
                        and _is_temperature_unsupported_error(resp.text)
                    ):
                        mark_model_no_temperature(spec.model_id, spec.id)
                        text_payload.pop("temperature", None)
                        resp = await client.post(
                            url,
                            headers={"Authorization": f"Bearer {api_key}"},
                            json=text_payload,
                        )
                # Graceful fallback if a legacy gateway caps max_tokens below 16384
                if (
                    resp.status_code in (400, 422)
                    and effective_max_tokens > 8192
                    and "max_tokens" in (resp.text or "").lower()
                ):
                    retry_payload = dict(payload)
                    retry_payload["max_tokens"] = 8192
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=retry_payload,
                    )
                latency = int((time.perf_counter() - t0) * 1000)
                raw_resp_text = ""
                try:
                    raw_resp_text = str(resp.text or "")
                except Exception:
                    raw_resp_text = ""
                if resp.status_code != 200:
                    err_detail = f"HTTP {resp.status_code}: {raw_resp_text[:400]}"
                    logger.warning("Cloud node %s HTTP error: %s", spec.id, err_detail)
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(spec.id, ok=False, latency_ms=latency, error=err_detail[:220])
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=spec.id,
                        content="",
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=False,
                        degraded=True,
                        error=err_detail,
                        model_used=spec.model_id,
                    )
                try:
                    data = resp.json()
                except Exception as parse_exc:
                    err_detail = f"JSON解析异常 ({type(parse_exc).__name__}, HTTP {resp.status_code}): {parse_exc} | raw={raw_resp_text[:400]}"
                    logger.warning("Cloud node %s JSON parse failed: %s", spec.id, err_detail)
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(spec.id, ok=False, latency_ms=latency, error=err_detail[:220])
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=spec.id,
                        content="",
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=False,
                        degraded=True,
                        error=err_detail,
                        model_used=spec.model_id,
                    )
                text, diag_hint = extract_openai_message_text(data, node_id=spec.id)
                if not is_valid_model_text(text):
                    try:
                        raw_body = (raw_resp_text or json.dumps(data, ensure_ascii=False))[:480]
                    except Exception:
                        raw_body = str(data)[:480]
                    hint_part = f", {diag_hint}" if diag_hint else ""
                    err_detail = f"空/无效响应 (HTTP {resp.status_code}{hint_part}): {raw_body}"
                    logger.warning("Cloud node %s failed validity check: %s", spec.id, err_detail)
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(spec.id, ok=False, latency_ms=latency, error=err_detail[:220])
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=spec.id,
                        content="",
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=False,
                        degraded=True,
                        error=err_detail,
                        model_used=spec.model_id,
                    )
                choices = data.get("choices") if isinstance(data.get("choices"), list) else []
                fr_raw = ""
                if choices and isinstance(choices[0], dict):
                    fr_raw = str(choices[0].get("finish_reason") or "")
                if not fr_raw:
                    fr_raw = str(data.get("stop_reason") or "")
                is_truncated = fr_raw.strip().lower() in ("length", "max_tokens", "max_output_tokens")
                trunc_warn: Optional[str] = None
                if is_truncated:
                    trunc_warn = f"⚠️ 已触及 max_tokens({effective_max_tokens}) 上限被截断 (finish_reason={fr_raw})"
                    logger.warning("Cloud node %s output truncated: %s", spec.id, trunc_warn)

                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                tokens, cost = self._compute_usage_cost(
                    node_id=spec.id,
                    usage=usage,
                    prompt_len=len(prompt) + len(system_prompt) + history_chars,
                    reply_len=len(text),
                    spec=spec,
                )
                try:
                    from kernel.brain_topology import record_node_health
                    record_node_health(spec.id, ok=True, latency_ms=latency, error=trunc_warn)
                except Exception:
                    pass
                return NodeCallResult(
                    node_id=spec.id,
                    content=text,
                    latency_ms=latency,
                    cost_cny=cost,
                    ok=True,
                    error=trunc_warn,
                    tokens_est=tokens,
                    model_used=spec.model_id,
                    finish_reason=fr_raw,
                    truncated=is_truncated,
                )
        except httpx.TimeoutException as exc:
            lat = int((time.perf_counter() - t0) * 1000)
            if isinstance(exc, httpx.ConnectTimeout):
                err_detail = f"网络/代理连接超时 (ConnectTimeout >45s，非模型思考超时): {exc}"
            else:
                err_detail = f"模型响应超时 ({type(exc).__name__} >{effective_read_timeout:.0f}s): {exc}"
            logger.warning("Cloud node %s timeout: %s", spec.id, err_detail)
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(spec.id, ok=False, latency_ms=lat, error=err_detail[:220])
            except Exception:
                pass
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=lat,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_detail,
                model_used=spec.model_id,
            )
        except Exception as exc:
            lat = int((time.perf_counter() - t0) * 1000)
            err_detail = f"{type(exc).__name__}: {exc}"
            logger.warning("Cloud node %s exception: %s", spec.id, err_detail)
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(spec.id, ok=False, latency_ms=lat, error=err_detail[:220])
            except Exception:
                pass
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=lat,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_detail,
                model_used=spec.model_id,
            )

    @staticmethod
    def _build_vertex_httpx_kwargs(timeout: float, settings: Optional[KernelSettings]) -> Dict[str, Any]:
        """Build httpx.AsyncClient kwargs with trust_env=True, explicit read timeout, and optional proxy."""
        read_t = float(timeout or DEFAULT_CLOUD_TIMEOUT_SEC)
        kw: Dict[str, Any] = {
            "timeout": httpx.Timeout(connect=45.0, read=read_t, write=60.0, pool=30.0),
            "trust_env": True,
        }
        proxy_url = str(getattr(settings, "vertex_proxy_url", "") or "").strip()
        if proxy_url:
            kw["proxy"] = proxy_url
        return kw

    @staticmethod
    def _collect_vertex_media(
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        """Extract valid `(mime_type, base64_data)` tuples for images and PDFs."""
        media: List[Tuple[str, str]] = []
        for item in [*(images or []), *(documents or [])]:
            if not isinstance(item, dict):
                continue
            parsed = _parse_data_url(str(item.get("data_url", "")))
            if parsed:
                mime, b64 = parsed
                if mime.startswith("image/") or mime == "application/pdf":
                    media.append((mime, b64))
                    continue
            mime = str(item.get("mime_type", "")).strip().lower()
            b64 = str(item.get("data_b64", "")).strip()
            if (mime.startswith("image/") or mime == "application/pdf") and b64:
                media.append((mime, b64))
        return media[:6]

    @staticmethod
    def _build_vertex_gemini_payload(
        prompt: str,
        system_prompt: str,
        history_messages: Optional[List[Dict[str, str]]] = None,
        media: Optional[List[Tuple[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build Vertex AI Gemini `generateContent` JSON request body."""
        contents: List[Dict[str, Any]] = []
        for m in (history_messages or []):
            role = "model" if m.get("role") == "assistant" else "user"
            txt = str(m.get("content", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})

        user_parts: List[Dict[str, Any]] = [{"text": prompt}]
        for mime, b64 in (media or []):
            user_parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        contents.append({"role": "user", "parts": user_parts})

        # Ensure thinking-enabled Gemini models (e.g. gemini-helium) always have >=512 tokens
        # and default to 16384 for untruncated long-form / HTML outputs.
        out_tokens = max(512, int(max_tokens)) if (max_tokens is not None and max_tokens > 0) else DEFAULT_CLOUD_MAX_TOKENS
        eff_temp = round(max(0.0, min(1.5, float(temperature))), 2) if temperature is not None else 0.4
        gen_cfg: Dict[str, Any] = {
            "temperature": eff_temp,
            "maxOutputTokens": out_tokens,
        }

        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_prompt and system_prompt.strip():
            body["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}
        return body

    @staticmethod
    def _parse_vertex_gemini_response(data: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Parse Vertex AI Gemini `generateContent` visible non-thought parts and `usageMetadata`."""
        candidates = data.get("candidates") if isinstance(data.get("candidates"), list) else []
        answer_parts: List[str] = []
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") or {}
            parts = content.get("parts") if isinstance(content, dict) and isinstance(content.get("parts"), list) else []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if p.get("thought"):
                    continue
                txt = p.get("text")
                if isinstance(txt, str) and txt.strip():
                    answer_parts.append(txt)
        text = "\n".join(answer_parts).strip()

        meta = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        pt = int(meta.get("promptTokenCount") or 0)
        ct_cand = int(meta.get("candidatesTokenCount") or 0)
        ct_thought = int(meta.get("thoughtsTokenCount") or 0)
        ct = ct_cand + ct_thought
        total = int(meta.get("totalTokenCount") or (pt + ct))
        usage = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": total,
        }
        return text, usage

    @staticmethod
    def _build_vertex_claude_payload(
        prompt: str,
        system_prompt: str,
        history_messages: Optional[List[Dict[str, str]]] = None,
        media: Optional[List[Tuple[str, str]]] = None,
        max_tokens: Optional[int] = None,
        include_pdf_docs: bool = True,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build Vertex AI Anthropic Claude `rawPredict` JSON request body."""
        messages: List[Dict[str, Any]] = []
        for m in (history_messages or []):
            role = "assistant" if m.get("role") == "assistant" else "user"
            txt = str(m.get("content", "")).strip()
            if txt:
                messages.append({"role": role, "content": txt})

        blocks: List[Dict[str, Any]] = []
        for mime, b64 in (media or []):
            if mime.startswith("image/"):
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )
            elif mime == "application/pdf" and include_pdf_docs:
                blocks.append(
                    {
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": b64},
                    }
                )
        blocks.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": blocks if len(blocks) > 1 else prompt})

        eff_temp = round(max(0.0, min(1.0, float(temperature))), 2) if temperature is not None else 0.4
        body: Dict[str, Any] = {
            "anthropic_version": VERTEX_ANTHROPIC_VERSION,
            "max_tokens": max(256, int(max_tokens or DEFAULT_CLOUD_MAX_TOKENS)),
            "temperature": eff_temp,
            "messages": messages,
        }
        if system_prompt and system_prompt.strip():
            body["system"] = system_prompt.strip()
        # Vertex rawPredict strictly carries model ID in the URL path, never in the JSON body.
        body.pop("model", None)
        return body

    @staticmethod
    def _parse_vertex_claude_response(data: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Parse Vertex AI Anthropic Claude `rawPredict` response text and `usage`."""
        blocks = data.get("content") if isinstance(data.get("content"), list) else []
        texts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        text = "\n".join(texts).strip()
        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        pt = int(raw_usage.get("input_tokens") or 0)
        ct = int(raw_usage.get("output_tokens") or 0)
        usage = {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
        }
        return text, usage

    async def _call_vertex_ai(
        self,
        spec: ComputeNodeSpec,
        prompt: str,
        system_prompt: str,
        settings: KernelSettings,
        timeout: float,
        history_messages: Optional[List[Dict[str, str]]] = None,
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        """Direct httpx caller for Google Vertex AI (Gemini generateContent & Claude rawPredict)."""
        t0 = time.perf_counter()
        project = (spec.vertex_project or settings.vertex_project_id or DEFAULT_VERTEX_PROJECT).strip()
        location = (spec.vertex_location or settings.vertex_location or DEFAULT_VERTEX_LOCATION).strip()
        publisher = resolve_vertex_publisher(spec)
        model_id = (spec.model_id or ("claude-sonnet-5-6" if publisher == "anthropic" else "gemini-helium")).strip()
        url = build_vertex_endpoint_url(project, location, publisher, model_id)
        media = self._collect_vertex_media(images=images, documents=documents)
        history_chars = sum(len(str(m.get("content", ""))) for m in (history_messages or []))

        try:
            token, _auth_source = await self.vertex_auth.get_token(force_refresh=False)
        except Exception as exc:
            err_msg = f"Vertex ADC 鉴权失败: {exc}"
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(spec.id, ok=False, latency_ms=0, error=err_msg)
            except Exception:
                pass
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=0,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_msg,
                model_used=model_id,
            )

        if publisher == "anthropic":
            payload = self._build_vertex_claude_payload(
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                media=media,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            payload.pop("model", None)
        else:
            payload = self._build_vertex_gemini_payload(
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                media=media,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        client_kwargs = self._build_vertex_httpx_kwargs(timeout=timeout, settings=settings)
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                }
                resp = await client.post(url, headers=headers, json=payload)

                # Automatic one-shot token refresh retry on HTTP 401
                if resp.status_code == 401:
                    token, _auth_source = await self.vertex_auth.get_token(force_refresh=True)
                    headers["Authorization"] = f"Bearer {token}"
                    resp = await client.post(url, headers=headers, json=payload)

                # Graceful fallback if Claude rejects PDF document block (keep images + text)
                if resp.status_code in (400, 422) and publisher == "anthropic" and any(m == "application/pdf" for m, _ in media):
                    fallback_payload = self._build_vertex_claude_payload(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        history_messages=history_messages,
                        media=media,
                        max_tokens=max_tokens,
                        include_pdf_docs=False,
                    )
                    fallback_payload.pop("model", None)
                    resp = await client.post(url, headers=headers, json=fallback_payload)

                latency = int((time.perf_counter() - t0) * 1000)
                if resp.status_code != 200:
                    body_snippet = " ".join((resp.text or "").split())[:480]
                    err_detail = f"Vertex HTTP {resp.status_code} ({model_id} @ {location}): {body_snippet}"
                    logger.warning("Vertex call failed [%s] %s -> %s", spec.id, url, err_detail)
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(spec.id, ok=False, latency_ms=latency, error=err_detail)
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=spec.id,
                        content="",
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=False,
                        degraded=True,
                        error=err_detail,
                        model_used=model_id,
                    )

                data = resp.json()
                if publisher == "anthropic":
                    text, usage = self._parse_vertex_claude_response(data)
                    finish_reason = str(data.get("stop_reason") or "")
                else:
                    text, usage = self._parse_vertex_gemini_response(data)
                    cands = data.get("candidates") if isinstance(data.get("candidates"), list) else []
                    finish_reason = str((cands[0] or {}).get("finishReason") or "") if (cands and isinstance(cands[0], dict)) else ""

                if not is_valid_model_text(text):
                    raw_snippet = json.dumps(data, ensure_ascii=False)[:480]
                    err_detail = (
                        f"Vertex 返回空/无效内容 (HTTP {resp.status_code}, {model_id}, finishReason={finish_reason or 'UNKNOWN'}): {raw_snippet}"
                    )
                    try:
                        from kernel.brain_topology import record_node_health
                        record_node_health(spec.id, ok=False, latency_ms=latency, error=err_detail)
                    except Exception:
                        pass
                    return NodeCallResult(
                        node_id=spec.id,
                        content="",
                        latency_ms=latency,
                        cost_cny=0.0,
                        ok=False,
                        degraded=True,
                        error=err_detail,
                        model_used=model_id,
                    )

                is_truncated = finish_reason.strip().lower() in ("length", "max_tokens", "max_output_tokens")
                trunc_warn: Optional[str] = None
                if is_truncated:
                    trunc_warn = f"⚠️ 已触及 max_tokens 上限被截断 (finish_reason={finish_reason})"
                    logger.warning("Vertex node %s output truncated: %s", spec.id, trunc_warn)

                tokens, cost = self._compute_usage_cost(
                    node_id=spec.id,
                    usage=usage,
                    prompt_len=len(prompt) + len(system_prompt) + history_chars,
                    reply_len=len(text),
                    spec=spec,
                )
                try:
                    from kernel.brain_topology import record_node_health
                    record_node_health(spec.id, ok=True, latency_ms=latency, error=trunc_warn)
                except Exception:
                    pass
                return NodeCallResult(
                    node_id=spec.id,
                    content=text,
                    latency_ms=latency,
                    cost_cny=cost,
                    ok=True,
                    error=trunc_warn,
                    tokens_est=tokens,
                    model_used=model_id,
                    finish_reason=finish_reason,
                    truncated=is_truncated,
                )
        except httpx.TimeoutException as exc:
            lat = int((time.perf_counter() - t0) * 1000)
            if isinstance(exc, httpx.ConnectTimeout):
                err_msg = f"Vertex AI 网络/代理连接超时 (ConnectTimeout >45s，请检查代理，{model_id})"
            else:
                err_msg = f"Vertex AI 模型响应超时 ({type(exc).__name__} >{timeout:.0f}s, {model_id})"
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(spec.id, ok=False, latency_ms=lat, error=err_msg)
            except Exception:
                pass
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=lat,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_msg,
                model_used=model_id,
            )
        except Exception as exc:
            lat = int((time.perf_counter() - t0) * 1000)
            err_msg = f"Vertex AI 调用异常 ({type(exc).__name__}): {exc}"
            try:
                from kernel.brain_topology import record_node_health
                record_node_health(spec.id, ok=False, latency_ms=lat, error=err_msg)
            except Exception:
                pass
            return NodeCallResult(
                node_id=spec.id,
                content="",
                latency_ms=lat,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=err_msg,
                model_used=model_id,
            )

    def _compute_usage_cost(
        self,
        node_id: str,
        usage: Dict[str, Any],
        prompt_len: int,
        reply_len: int,
        spec: Optional[ComputeNodeSpec] = None,
    ) -> tuple[int, float]:
        """Compute token count & CNY cost from usage dict, preferring registry pricing."""
        tokens = 0
        pt = 0
        ct = 0
        if isinstance(usage, dict):
            raw_pt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
            raw_ct = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            if isinstance(raw_pt, (int, float)):
                pt = int(raw_pt)
            if isinstance(raw_ct, (int, float)):
                ct = int(raw_ct)
            total = usage.get("total_tokens")
            if isinstance(total, (int, float)) and total > 0:
                tokens = int(total)
            elif (pt + ct) > 0:
                tokens = pt + ct

            explicit_cost = usage.get("cost_cny") if "cost_cny" in usage else usage.get("cost")
            if isinstance(explicit_cost, (int, float)) and explicit_cost >= 0:
                if tokens <= 0:
                    tokens = max(1, (prompt_len + reply_len) // 2)
                return tokens, round(float(explicit_cost), 6)

        if tokens <= 0:
            tokens = max(120, (prompt_len + reply_len) // 2)
            pt = max(1, prompt_len // 2)
            ct = max(1, reply_len // 2)

        if spec and spec.provider_type in ("openai_compat", "vertex_ai") and (pt or ct):
            return tokens, estimate_cost_cny(spec, pt, ct)

        cost = round((tokens / 1000.0) * MODEL_PRICE_CNY_PER_1K.get(node_id, 0.002), 6)
        return tokens, cost

    async def _invoke_call_doctor(
        self,
        node_id: str,
        prompt: str,
        system_prompt: str,
        history_messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
    ) -> tuple[bool, str, Dict[str, Any]]:
        fn = self._call_doctor_fn
        assert fn is not None
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        full_messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history_messages:
            full_messages.extend(history_messages)
        full_messages.append({"role": "user", "content": prompt})

        effective_prompt = prompt
        extra_kwargs: Dict[str, Any] = {}
        if max_tokens is not None and ("max_tokens" in params or has_var_kw):
            extra_kwargs["max_tokens"] = int(max_tokens)
        if history_messages:
            if "messages" in params or has_var_kw:
                extra_kwargs["messages"] = full_messages
            elif "history" in params:
                extra_kwargs["history"] = history_messages
            else:
                hist_lines = [
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                    for m in history_messages
                ]
                effective_prompt = "【历史对话上下文】\n" + "\n".join(hist_lines) + "\n\n【当前输入】\n" + prompt

        def _sync_call() -> Any:
            kwargs: Dict[str, Any] = dict(extra_kwargs)
            if "system" in params:
                kwargs["system"] = system_prompt
            elif "system_prompt" in params:
                kwargs["system_prompt"] = system_prompt

            if len(params) >= 2:
                return fn(node_id, effective_prompt, **kwargs)
            return fn(effective_prompt)

        if inspect.iscoroutinefunction(fn):
            kwargs = dict(extra_kwargs)
            if "system" in params:
                kwargs["system"] = system_prompt
            elif "system_prompt" in params:
                kwargs["system_prompt"] = system_prompt
            res = await fn(node_id, effective_prompt, **kwargs)
        else:
            res = await asyncio.to_thread(_sync_call)

        def _finalize(ok_flag: bool, raw_val: Any, usage_obj: Any) -> Tuple[bool, str, Dict[str, Any]]:
            txt = _extract_content_blocks(raw_val) if isinstance(raw_val, (str, list, type(None))) else str(raw_val).strip()
            usage_dict = usage_obj if isinstance(usage_obj, dict) else {}
            if not ok_flag or not is_valid_model_text(txt):
                return (False, "", usage_dict)
            return (True, txt, usage_dict)

        # Unpack (ok, text, usage) 3-tuple returned by doctors.py:call_doctor
        if isinstance(res, (tuple, list)):
            if len(res) >= 3:
                return _finalize(bool(res[0]), res[1], res[2])
            if len(res) == 2:
                return _finalize(bool(res[0]), res[1], {})
            if len(res) == 1:
                return _finalize(True, res[0], {})
            return (False, "", {})

        if isinstance(res, dict):
            ok_flag = bool(res.get("ok", True))
            raw_text = res.get("content") if "content" in res else res.get("text", "")
            return _finalize(ok_flag, raw_text, res.get("usage"))

        return _finalize(True, res, {})

    def _build_sandbox_reply(self, node_id: str, prompt: str) -> str:
        role_map = {
            "deepseek": "架构与主逻辑实现",
            "mimo": "边界条件与轻量化精简审查",
            "kimi": "长上下文一致性与文档提纯",
            "mistral": "接口契约校验与防御性异常处理",
            "minimax": "交互表达与可读性润色",
        }
        role = role_map.get(node_id, "蜂群协作节点")
        snippet = prompt.strip().replace("\n", " ")[:120]
        return (
            f"[{self.get_display_name(node_id)} · {role}]\n"
            f"针对刺激「{snippet}」已完成契约级并行求解：\n"
            f"1. 已严格遵循输入输出契约，无越界副作用；\n"
            f"2. 已通过血脑屏障脱敏检查与 ATP 预算控制；\n"
            f"3. 建议采用模块化最小实现并附带自动化断言。"
        )
