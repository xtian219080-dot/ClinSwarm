"""Synaptic Swarm Microkernel (突触蜂群微内核).

Core Principles:
1. All Enabled Nodes Are Equal Swarm Members + Materialized Same-Model Cloning:
   - Abolishes hardcoded vendor chains and `Conductor / Hands` split.
   - `spawn_bee(bee_id, model_id, track, role_slice, info_slice, stance, temperature=None)`
     instantiates any enabled local or cloud model into one or more logical bees with:
       * independent `bee_id` (e.g. `deepseek#explore_1`, `deepseek#veto_2`),
       * completely isolated `messages` context (never sees peers' reasoning),
       * stance-differentiated default temperature (`explore: 0.7`, `falsify/verify: 0.1`,
         `synthesize: 0.3`) and distinct `info_slice` for genuine diversity.
   - Physical Execution Split (16GB-RAM-safe):
       * Cloud multi-instance (including same-model clones): true physical concurrency via `asyncio.gather`.
       * Local MLX multi-instance: reuses the single local MLX instance & single-concurrency lock via
         time-sliced serial context switching (fresh isolated context per bee, never reloads weights).
2. Thalamus Associative Tools & Local Small-Model Fault Tolerance:
   - Full toolset: `spawn_bee`, `update_field`, `wake_system2`, `deliver`.
   - Fault-tolerant JSON parser strips Markdown fences, repairs trailing commas / single quotes /
     unclosed braces; after 2 consecutive parse failures (in non-offline mode), automatically falls
     back to the default cloud System-2 outer brain so it never hangs or errors out.
   - Multi-deliverable track decomposition helper (`decompose_tracks_with_slow_brain`): calls a cloud
     outer brain ONCE for a pure-JSON track & `depends_on` table ONLY (strictly forbidden from solving
     the task), preventing lazy decomposition by a small local 4B thalamus.
3. Immutable Brainstem Constitution (hard-locked in Python — models & evolution CANNOT modify):
   - Single-turn budget hard fuse (default ¥0.50; respects user's configured fuse ceiling).
   - Hard evolution locks: max 5 logical bees per turn, max 3 evolution rounds per turn.
   - Cloud default `max_tokens=16384`, read timeout `120s`.
   - BBB hard network block: in `local_offline` / `local_only` mode, physically blocks ALL cloud calls.
   - Direct Delivery Gate: when a strong cloud model produces the final artifact and not in `local_only`,
     directly returns the complete specimen from `artifact_store` as `final_artifact`, skipping trailing
     local distillation and shared-blackboard discussion concatenation.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from kernel.config import KernelSettings
from kernel.doctors_adapter import (
    DEFAULT_CLOUD_MAX_TOKENS,
    DEFAULT_CLOUD_TIMEOUT_SEC,
    DoctorsAdapter,
    NodeCallResult,
)
from kernel.orchestrator import is_flagship_cloud_node, is_strong_cloud_delivery_node
from kernel.registry import is_local_mlx_node, list_registry_nodes
from kernel.synaptic_evolution import (
    classify_neuromodulator_pool,
    get_pool_weights,
    load_synaptic_weights,
)
from kernel.synaptic_field import (
    FIRING_THRESHOLD,
    VALID_STANCES,
    SynapticConcentrationDish,
    clean_evidence_payload,
)

BeeStance = Literal["explore", "falsify", "verify", "synthesize"]


@dataclass(frozen=True)
class BrainstemConstitution:
    """Immutable Python-enforced brainstem safety redlines (unmodifiable by models or evolution)."""

    default_turn_budget_cny: float = 0.50
    max_bees_per_turn: int = 5
    max_evolution_rounds: int = 3
    cloud_max_tokens: int = DEFAULT_CLOUD_MAX_TOKENS  # 16384
    cloud_read_timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC  # 120.0
    thalamus_max_parse_failures: int = 2
    firing_threshold: float = FIRING_THRESHOLD  # 0.80


BRAINSTEM_CONSTITUTION = BrainstemConstitution()

STANCE_DEFAULT_TEMPERATURE: Dict[str, float] = {
    "explore": 0.7,
    "falsify": 0.1,
    "verify": 0.1,
    "synthesize": 0.3,
}

STANCE_INSTRUCTIONS: Dict[str, str] = {
    "explore": "立场[explore · 发散建构]：提出完整、高信息密度的核心方案或初稿，完整保留关键前提、量化指标、边界条件或可运行代码。",
    "falsify": "立场[falsify · 严苛证伪]：专门寻找硬伤、临床禁忌、统计学误用（如混淆 FPR 与 1-PPV）、代码缺陷与反例；发现硬伤立即发 type='veto' 红牌，无硬伤则说明验证依据。",
    "verify": "立场[verify · 独立核验]：独立复算关键数值、核查代码完整性与格式红线；核验通过则输出确认依据与完整修订成品，发现缺口立即亮红牌或求救。",
    "synthesize": "立场[synthesize · 终稿收口]：吸收已验证的高浓度证据并静默修复全部漏洞，直接输出完整、独立、可直接交付给用户的最终成品正文。",
}

BEE_PRE_WORK_CONTRACT = (
    "【微蜂工作前契约】\n"
    "1. 能力自检：若任务超出你的能力边界或缺乏关键证据，严禁硬编，立即在卡片中返回 type='help'、self_fit={capable:false, gap:'具体缺口'} 呼叫丘脑摇人。\n"
    "2. 红牌熔断：若发现临床绝对禁忌、数学/统计硬伤（如混淆 FPR 与 1-PPV）或致命逻辑/代码漏洞，立即返回 type='veto' 红牌并写明完整依据。\n"
    "3. 干货优先：严禁寒暄与废话；可在正文末尾附一行 `CARD_JSON: {\"type\":\"hypothesis|evidence|veto|help\",\"payload\":\"最小完整证据单元\",\"self_fit\":{\"capable\":true,\"gap\":\"\"}}`，完整成品正文直接输出在正文区（存入标本抽屉）。"
)


class BBBNetworkBlockedError(PermissionError):
    """Raised when a cloud call is attempted while BBB local_only / local_offline is active."""


class BrainstemFuseError(RuntimeError):
    """Raised when a turn hits the Brainstem Constitution hard budget or evolution fuse."""


def resolve_stance_temperature(stance: str, temperature: Optional[float] = None) -> float:
    """Resolve explicit temperature override or stance-differentiated default temperature."""
    if temperature is not None:
        return round(max(0.0, min(1.5, float(temperature))), 2)
    st = str(stance or "explore").strip().lower()
    return STANCE_DEFAULT_TEMPERATURE.get(st, 0.4)


def parse_thalamus_tool_commands(raw_text: str) -> Tuple[bool, List[Dict[str, Any]], str]:
    """Fault-tolerant JSON parser for small local thalamus tool commands.

    - Automatically strips Markdown ```json ... ``` fences and surrounding prose.
    - Repairs common small-model malformations: trailing commas, single-quoted strings,
      unclosed brackets/braces.
    Returns `(ok, commands_list, error_reason)`.
    """
    text = str(raw_text or "").strip()
    if not text:
        return False, [], "空响应"

    # Strip <think>...</think> blocks if any
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    # Extract fenced JSON block if present
    fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_m:
        candidate = fence_m.group(1).strip()
    else:
        # Locate outermost JSON object or array
        first_obj = text.find("{")
        first_arr = text.find("[")
        starts = [i for i in (first_obj, first_arr) if i >= 0]
        if not starts:
            return False, [], "未找到 JSON 起始符号"
        start = min(starts)
        end_obj = text.rfind("}")
        end_arr = text.rfind("]")
        end = max(end_obj, end_arr)
        candidate = text[start : end + 1] if end > start else text[start:]

    attempts = [candidate]
    # Repair pass 1: strip trailing commas before } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    attempts.append(repaired)
    # Repair pass 2: replace single quotes on keys/values when no double quotes present
    if "'" in repaired:
        sq_fixed = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', repaired)
        sq_fixed = re.sub(r",\s*([}\]])", r"\1", sq_fixed)
        attempts.append(sq_fixed)
    # Repair pass 3: auto-close unbalanced braces/brackets
    for base in list(attempts):
        open_curly = base.count("{") - base.count("}")
        open_sq = base.count("[") - base.count("]")
        if open_curly > 0 or open_sq > 0:
            closed = base + ("]" * max(0, open_sq)) + ("}" * max(0, open_curly))
            closed = re.sub(r",\s*([}\]])", r"\1", closed)
            attempts.append(closed)

    parsed: Any = None
    last_err = ""
    for cand in attempts:
        try:
            parsed = json.loads(cand)
            break
        except Exception as exc:
            last_err = str(exc)

    if parsed is None:
        return False, [], f"JSON 解析失败: {last_err}"

    # Normalize into a list of tool call dicts
    raw_cmds: List[Any] = []
    if isinstance(parsed, list):
        raw_cmds = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("actions"), list):
            raw_cmds = parsed["actions"]
        elif isinstance(parsed.get("tools"), list):
            raw_cmds = parsed["tools"]
        elif isinstance(parsed.get("commands"), list):
            raw_cmds = parsed["commands"]
        elif "tool" in parsed or "action" in parsed:
            raw_cmds = [parsed]
        else:
            return False, [], "JSON 对象缺少 actions/tools/tool 字段"
    else:
        return False, [], "JSON 顶层非对象或数组"

    valid_tools = {"spawn_bee", "update_field", "wake_system2", "deliver"}
    cleaned: List[Dict[str, Any]] = []
    for item in raw_cmds:
        if not isinstance(item, dict):
            continue
        tname = str(item.get("tool") or item.get("name") or item.get("cmd") or "").strip().lower()
        if tname not in valid_tools:
            continue
        args = item.get("args") if isinstance(item.get("args"), dict) else {
            k: v for k, v in item.items() if k not in ("tool", "name", "cmd")
        }
        cleaned.append({"tool": tname, "args": args})

    if not cleaned:
        return False, [], "未解析出合法丘脑工具指令（spawn_bee/update_field/wake_system2/deliver）"
    return True, cleaned, ""


def extract_bee_card_and_artifact(raw_content: str, fallback_stance: str = "explore") -> Tuple[Dict[str, Any], str]:
    """Split a bee's response into its structured card epitope metadata and clean full artifact text."""
    text = str(raw_content or "").strip()
    card_meta: Dict[str, Any] = {}
    body = text

    m = re.search(r"CARD_JSON\s*:\s*(\{[\s\S]*?\})\s*$", text, flags=re.IGNORECASE)
    if m:
        raw_json = m.group(1)
        body = text[: m.start()].strip() or text
        try:
            parsed = json.loads(re.sub(r",\s*([}\]])", r"\1", raw_json))
            if isinstance(parsed, dict):
                card_meta = parsed
        except Exception:
            card_meta = {}

    ctype = str(card_meta.get("type") or "").strip().lower()
    if ctype not in ("hypothesis", "evidence", "veto", "help"):
        low = text.lower()
        if fallback_stance == "falsify" and any(k in low for k in ("红牌", "禁忌", "致命漏洞", "严重错误", "veto")):
            ctype = "veto"
        elif any(k in low for k in ("超出能力边界", "无法独立完成", "呼叫丘脑", "type='help'")):
            ctype = "help"
        elif fallback_stance == "verify":
            ctype = "evidence"
        else:
            ctype = "hypothesis"

    raw_payload = str(card_meta.get("payload") or "").strip()
    if not raw_payload:
        # Derive high-SNR minimal evidence summary from first substantive non-heading lines
        lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("```")]
        raw_payload = " ".join(lines[:2]) if lines else body[:240]

    sf = card_meta.get("self_fit") if isinstance(card_meta.get("self_fit"), dict) else {}
    self_fit = {
        "capable": bool(sf.get("capable", ctype != "help")),
        "gap": str(sf.get("gap") or ("需要更高阶模型协助核验" if ctype == "help" else "")),
    }
    return {
        "type": ctype,
        "payload": clean_evidence_payload(raw_payload),
        "self_fit": self_fit,
    }, body


def parse_track_decomposition_json(raw_text: str) -> List[Dict[str, Any]]:
    """Parse pure-JSON track decomposition table returned by cloud slow-brain helper."""
    text = str(raw_text or "").strip()
    fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_m:
        text = fence_m.group(1).strip()
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        return []
    end = max(text.rfind("}"), text.rfind("]"))
    cand = re.sub(r",\s*([}\]])", r"\1", text[start : end + 1] if end > start else text[start:])
    try:
        parsed = json.loads(cand)
    except Exception:
        return []

    raw_tracks = parsed.get("tracks") if isinstance(parsed, dict) else parsed
    if not isinstance(raw_tracks, list):
        return []
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for item in raw_tracks:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("track") or item.get("id") or "").strip()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        deps_raw = item.get("depends_on") if isinstance(item.get("depends_on"), list) else []
        deps = [str(d).strip() for d in deps_raw if str(d).strip() and str(d).strip() != tid]
        out.append(
            {
                "track": tid,
                "goal": str(item.get("goal") or item.get("title") or tid).strip(),
                "depends_on": list(dict.fromkeys(deps)),
                "required": bool(item.get("required", True)),
            }
        )
    return out


async def decompose_tracks_with_slow_brain(
    *,
    prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    slow_brain_node: str,
    local_only_locked: bool = False,
) -> List[Dict[str, Any]]:
    """Prevent lazy 4B local thalamus decomposition on multi-deliverable tasks.

    Calls a cloud slow-thinking outer brain ONCE to output ONLY a pure-JSON track splitting
    & `depends_on` dependency table (strictly forbidden from solving the task itself!).
    """
    if local_only_locked or not slow_brain_node or is_local_mlx_node(slow_brain_node):
        return []

    decomp_prompt = (
        f"用户任务：\n{prompt[:1500]}\n\n"
        "请你**只输出纯 JSON 赛道切分与依赖关系表**，严禁顺带解题或写正文。\n"
        "赛道数量完全按任务真实解耦需求决定（无硬上限）；单交付物任务返回 1 条 main 赛道即可。\n"
        '格式示例：{"tracks": [{"track": "evidence_audit", "goal": "方法学与统计核查", "depends_on": []}, '
        '{"track": "clinical_plan", "goal": "临床处置与禁忌方案", "depends_on": ["evidence_audit"]}]}'
    )
    res = await adapter.call_cloud_node(
        node_id=slow_brain_node,
        prompt=decomp_prompt,
        system_prompt="你是任务赛道切分规划器，只能输出纯 JSON 赛道与 depends_on 依赖表，严禁解题。",
        settings=settings,
        max_tokens=768,
        temperature=0.1,
    )
    if not res.ok or not res.content.strip():
        return []
    return parse_track_decomposition_json(res.content)


# ---------------------------------------------------------------------------
# Thalamocortical Loop (混合丘脑：本地 4B 丘脑 + 云端轻量皮层联合调度)
# ---------------------------------------------------------------------------

THALAMUS_CONFIDENCE_THRESHOLD = 0.65
LONG_CONTEXT_ESCALATION_CHARS = 1800

# Low-cost high-IQ lightweight cloud cortex preference order (auto mode)
LIGHTWEIGHT_CORTEX_PRIORITY: Tuple[str, ...] = (
    "deepseek",
    "vertex_gemini",
    "kimi",
    "mimo",
    "mistral",
    "minimax",
    "cf_astra",
    "cf_opus",
)

_CLINICAL_DOMAIN_CUES = (
    "临床", "休克", "禁忌", "处方", "剂量", "病例", "病理", "分子机制", "审稿",
    "统计", "假阳性", "ppv", "fpr", "校准", "rct", "meta", "循证", "综述", "论文", "文献",
)
_ENGINEERING_DOMAIN_CUES = (
    "html", "css", "canvas", "单文件", "网页", "前端", "仪表盘", "dashboard", "代码",
    "python", "javascript", "typescript", "架构", "重构", "api", "算法", "脚本", "sql", "交互",
)
_CREATIVE_DOMAIN_CUES = (
    "脑暴", "创意", "故事", "策划", "世界观", "新课题", "发散", "商业计划",
)
_MULTI_PART_CONNECTORS = (
    "同时输出", "并生成", "以及附带", "分为两部分", "分为三部分", "第一步", "第二步",
    "第一部分", "第二部分", "并且写出", "再顺便写", "一方面", "另一方面",
)


def _strip_json_fences(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_m:
        text = fence_m.group(1).strip()
    return text


def _loads_tolerant_json(raw_text: str) -> Tuple[bool, Any, str]:
    text = _strip_json_fences(raw_text)
    if not text:
        return False, None, "空响应"
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        return False, None, "未检测到 JSON 起始符"
    end = max(text.rfind("}"), text.rfind("]"))
    cand = text[start : end + 1] if end > start else text[start:]
    attempts = [cand, re.sub(r",\s*([}\]])", r"\1", cand)]
    # Auto-close truncated braces/brackets
    repaired = attempts[-1]
    ob = repaired.count("{") - repaired.count("}")
    osq = repaired.count("[") - repaired.count("]")
    if ob > 0 or osq > 0:
        attempts.append(repaired + ("]" * max(0, osq)) + ("}" * max(0, ob)))
    last_err = ""
    for a in attempts:
        try:
            return True, json.loads(a), ""
        except Exception as exc:
            last_err = str(exc)
    return False, None, f"JSON 解析失败: {last_err}"


def assess_objective_complexity(prompt: str, *, context_chars: int = 0) -> Dict[str, Any]:
    """Pure-Python 0-token objective complexity assessment for Thalamocortical escalation.

    Detects:
    1. Multiple distinct sub-deliverables (numbered list items or explicit multi-part phrasing).
    2. Cross-domain / cross-modality overlap (e.g., clinical reasoning + interactive HTML/code).
    3. Long prompt/context exceeding `LONG_CONTEXT_ESCALATION_CHARS`.
    """
    raw = str(prompt or "").strip()
    low = raw.lower()
    reasons: List[str] = []

    # 1) Multi-deliverable numbered items (e.g. 1. / 2. / ① / ② / (1) / (2))
    numbered_lines = re.findall(r"(?:^|\n)\s*(?:\d+[\.\)、]|[①②③④⑤⑥⑦⑧⑨⑩]|\(\d+\)|（\d+）)", raw)
    inline_circled = re.findall(r"[①②③④⑤⑥⑦⑧⑨⑩]", raw)
    has_connectors = any(c in raw for c in _MULTI_PART_CONNECTORS)
    multi_deliverable = (len(numbered_lines) >= 2) or (len(set(inline_circled)) >= 2) or has_connectors
    if multi_deliverable:
        reasons.append("检测到多编号/多子交付物任务")

    # 2) Cross-domain / cross-modality detection
    domains_hit: List[str] = []
    if any(k in low for k in _CLINICAL_DOMAIN_CUES):
        domains_hit.append("clinical_research")
    if any(k in low for k in _ENGINEERING_DOMAIN_CUES):
        domains_hit.append("engineering_code")
    if any(k in low for k in _CREATIVE_DOMAIN_CUES):
        domains_hit.append("creative_explore")
    cross_domain = len(domains_hit) >= 2
    if cross_domain:
        reasons.append(f"检测到跨学科/跨模态融合需求（{'+'.join(domains_hit)}）")

    # 3) Long context check
    total_chars = len(raw) + max(0, int(context_chars or 0))
    long_context = total_chars >= LONG_CONTEXT_ESCALATION_CHARS
    if long_context:
        reasons.append(f"上下文较长（{total_chars} 字符）")

    return {
        "is_complex": bool(reasons),
        "reasons": reasons,
        "signals": {
            "multi_deliverable": multi_deliverable,
            "cross_domain": cross_domain,
            "domains_hit": domains_hit,
            "long_context": long_context,
            "total_chars": total_chars,
        },
    }


def select_lightweight_cloud_cortex(
    available_cloud_nodes: List[str],
    *,
    cloud_cortex_node: str = "auto",
    slow_brain_pool: Optional[List[str]] = None,
) -> Optional[str]:
    """Select the configured lightweight cloud cortex advisor node.

    - `"local_only"` -> returns `None` (cloud cortex explicitly disabled by user).
    - Specific node ID -> returns it if non-local and enabled/available.
    - `"auto"` -> chooses the best enabled low-cost high-IQ node (DeepSeek / Vertex Flash / etc.).
    """
    cfg = str(cloud_cortex_node or "auto").strip() or "auto"
    if cfg == "local_only":
        return None
    cloud_pool = [n for n in dict.fromkeys(available_cloud_nodes or []) if n and not is_local_mlx_node(n)]
    if not cloud_pool:
        return None
    if cfg != "auto":
        if cfg in cloud_pool:
            return cfg
        if not is_local_mlx_node(cfg):
            return cfg
    for cand in LIGHTWEIGHT_CORTEX_PRIORITY:
        if cand in cloud_pool:
            return cand
    for cand in (slow_brain_pool or []):
        if cand in cloud_pool:
            return cand
    return cloud_pool[0]


def parse_thalamus_triage_json(raw_text: str) -> Tuple[bool, Dict[str, Any], str]:
    """Parse local 4B thalamus fast-path screening output JSON.

    Expected keys: `rhythm`, `complexity`, `thalamus_confidence` (0..1),
    `needs_cortex_help` (bool), optional `tracks` and `actions`/`spawn_bees`.
    """
    ok, parsed, err = _loads_tolerant_json(raw_text)
    if not ok or not isinstance(parsed, dict):
        return False, {}, err or "本地丘脑未输出 JSON 对象"

    raw_conf = parsed.get("thalamus_confidence", parsed.get("confidence", None))
    if raw_conf is None:
        # Must explicitly provide either confidence or valid actions/complexity
        if not any(k in parsed for k in ("rhythm", "complexity", "actions", "spawn_bees", "tracks")):
            return False, {}, "本地丘脑 JSON 缺少置信度或调度字段"
        conf = 0.50
    else:
        try:
            conf = max(0.0, min(1.0, float(raw_conf)))
        except Exception:
            conf = 0.50

    complexity = str(parsed.get("complexity") or "simple").strip().lower()
    if complexity not in ("simple", "medium", "complex"):
        complexity = "complex" if conf < THALAMUS_CONFIDENCE_THRESHOLD else "simple"

    raw_tracks = parsed.get("tracks") if isinstance(parsed.get("tracks"), list) else []
    tracks: List[Dict[str, Any]] = []
    for item in raw_tracks:
        if isinstance(item, dict) and str(item.get("track") or item.get("id") or "").strip():
            tid = str(item.get("track") or item.get("id")).strip()
            deps = [str(d).strip() for d in (item.get("depends_on") or []) if str(d).strip() and str(d).strip() != tid]
            tracks.append(
                {
                    "track": tid,
                    "goal": str(item.get("goal") or tid).strip(),
                    "depends_on": list(dict.fromkeys(deps)),
                    "required": bool(item.get("required", True)),
                }
            )
    if not tracks:
        tracks = [{"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}]

    raw_bees = parsed.get("spawn_bees") if isinstance(parsed.get("spawn_bees"), list) else (
        parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
    )
    return True, {
        "rhythm": str(parsed.get("rhythm") or "").strip(),
        "complexity": complexity,
        "thalamus_confidence": round(conf, 4),
        "needs_cortex_help": bool(parsed.get("needs_cortex_help", False)),
        "reason": str(parsed.get("reason") or "").strip(),
        "tracks": tracks,
        "spawn_bees": [b for b in raw_bees if isinstance(b, dict)],
    }, ""


def parse_cortex_blueprint_json(raw_text: str) -> Tuple[bool, Dict[str, Any], str]:
    """Parse advisor-only pure-JSON scheduling blueprint from lightweight cloud cortex.

    Expected keys: `rhythm`, `tracks` (with `depends_on`), and initial `spawn_bees`
    (with `model_id`, `track`, `role_slice`, `info_slice`, `stance`, optional `bee_id`/`temperature`).
    """
    ok, parsed, err = _loads_tolerant_json(raw_text)
    if not ok or not isinstance(parsed, dict):
        return False, {}, err or "云端皮层未输出合法 JSON 蓝图"

    raw_tracks = parsed.get("tracks") if isinstance(parsed.get("tracks"), list) else []
    tracks: List[Dict[str, Any]] = []
    seen_tracks: Set[str] = set()
    for item in raw_tracks:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("track") or item.get("id") or "").strip()
        if not tid or tid in seen_tracks:
            continue
        seen_tracks.add(tid)
        deps_raw = item.get("depends_on") if isinstance(item.get("depends_on"), list) else []
        deps = [str(d).strip() for d in deps_raw if str(d).strip() and str(d).strip() != tid]
        tracks.append(
            {
                "track": tid,
                "goal": str(item.get("goal") or item.get("title") or tid).strip(),
                "depends_on": list(dict.fromkeys(deps)),
                "required": bool(item.get("required", True)),
            }
        )
    if not tracks:
        tracks = [{"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}]

    raw_bees = parsed.get("spawn_bees") if isinstance(parsed.get("spawn_bees"), list) else (
        parsed.get("bees") if isinstance(parsed.get("bees"), list) else []
    )
    bees: List[Dict[str, Any]] = []
    for idx, b in enumerate(raw_bees):
        if not isinstance(b, dict):
            continue
        mid = str(b.get("model_id") or "").strip()
        trk = str(b.get("track") or tracks[0]["track"]).strip() or "main"
        stance = str(b.get("stance") or "explore").strip().lower()
        if stance not in STANCE_DEFAULT_TEMPERATURE:
            stance = "explore"
        bees.append(
            {
                "bee_id": str(b.get("bee_id") or f"{mid or 'bee'}#{trk}_{idx + 1}").strip(),
                "model_id": mid,
                "track": trk,
                "role_slice": str(b.get("role_slice") or "核心执行").strip(),
                "info_slice": str(b.get("info_slice") or "").strip(),
                "stance": stance,
                "temperature": b.get("temperature"),
            }
        )

    return True, {
        "rhythm": str(parsed.get("rhythm") or "").strip(),
        "tracks": tracks,
        "spawn_bees": bees,
    }, ""


class SynapticSwarmKernel:
    """Synaptic Swarm Microkernel orchestrating equal local/cloud bees over a Concentration Dish.

    Enforces Brainstem Constitution redlines in Python:
    - Budget hard fuse (default ¥0.50 or user setting)
    - Max 5 logical bees per turn, max 3 evolution rounds
    - BBB physical network block on local_only / local_offline
    - Cloud max_tokens=16384 & read timeout=120s
    - Direct Delivery Gate for strong cloud flagship outputs
    """

    def __init__(
        self,
        *,
        adapter: DoctorsAdapter,
        settings: KernelSettings,
        original_prompt: str = "",
        original_intent_anchor: str = "",
        pool_name: Optional[str] = None,
        local_only_locked: bool = False,
        thalamus_node: str = "local_mlx",
        cloud_cortex_node: str = "auto",
        slow_brain_pool: Optional[List[str]] = None,
        available_cloud_nodes: Optional[List[str]] = None,
        available_local_nodes: Optional[List[str]] = None,
        thalamus_orders_block: str = "",
        bee_orders_block: str = "",
        budget_limit_cny: Optional[float] = None,
        weights_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.adapter = adapter
        self.settings = settings
        self.original_prompt = str(original_prompt or "").strip()
        self.original_intent_anchor = clean_evidence_payload(
            original_intent_anchor or self.original_prompt,
            safety_ceiling=260,
        )
        self.local_only_locked = bool(local_only_locked)
        self.thalamus_node = str(thalamus_node or "local_mlx")
        self.cloud_cortex_node = "local_only" if self.local_only_locked else (str(cloud_cortex_node or "auto").strip() or "auto")
        self.available_local_nodes = list(dict.fromkeys(available_local_nodes or ["local_mlx"]))
        self.available_cloud_nodes = [] if self.local_only_locked else list(dict.fromkeys(available_cloud_nodes or []))
        self.slow_brain_pool = [] if self.local_only_locked else list(dict.fromkeys(slow_brain_pool or self.available_cloud_nodes))
        self.thalamus_orders_block = str(thalamus_orders_block or "").strip()
        self.bee_orders_block = str(bee_orders_block or "").strip()

        raw_limit = (
            float(budget_limit_cny)
            if budget_limit_cny is not None
            else float(getattr(settings, "budget_limit_cny", BRAINSTEM_CONSTITUTION.default_turn_budget_cny))
        )
        self.budget_limit_cny = max(0.001, raw_limit)

        self.active_pool = classify_neuromodulator_pool(self.original_prompt, explicit_pool=pool_name)
        w = (
            dict(weights_override)
            if isinstance(weights_override, dict)
            else get_pool_weights(self.active_pool)
        )
        self.weights = w
        self.dish = SynapticConcentrationDish(
            lam=float(w.get("lambda", 0.80)),
            alpha=float(w.get("alpha", 0.35)),
            alpha_cross_vendor=float(w.get("alpha_cross_vendor", 0.38)),
            alpha_same_model=float(w.get("alpha_same_model", 0.24)),
            beta=float(w.get("beta", 0.60)),
            formula_expr=str(w.get("formula_expr") or "clamp(c * lam + alpha * confirm - beta * veto, 0.0, 1.0)"),
            firing_threshold=BRAINSTEM_CONSTITUTION.firing_threshold,
        )

        # Runtime accounting & strict constitution locks
        self.spent_cny: float = 0.0
        self.turn_tokens: int = 0
        self.bees_spawned: int = 0
        self.rounds_executed: int = 0
        self.thalamus_parse_failures: int = 0
        self.cloud_takeover_used: bool = False
        self.thalamocortical_trace: Optional[Dict[str, Any]] = None
        self.bee_records: List[Dict[str, Any]] = []
        self.local_serial_lock = asyncio.Lock()

    def _assert_constitution_budget(self) -> None:
        if self.spent_cny >= self.budget_limit_cny:
            raise BrainstemFuseError(
                f"脑干宪法预算硬熔断触发：本轮消耗 ¥{self.spent_cny:.4f} 已达上限 ¥{self.budget_limit_cny:.3f}"
            )

    def _assert_bbb_allowed(self, model_id: str) -> None:
        if self.local_only_locked and not is_local_mlx_node(model_id):
            raise BBBNetworkBlockedError(
                f"BBB 血脑屏障物理阻断：当前处于纯本地离线/隐私模式，严禁调用云端节点 {model_id}"
            )

    def _pick_default_slow_brain(self, exclude: Optional[Set[str]] = None) -> Optional[str]:
        if self.local_only_locked:
            return None
        ex = exclude or set()
        for nid in self.slow_brain_pool + self.available_cloud_nodes:
            if nid and not is_local_mlx_node(nid) and nid not in ex:
                return nid
        for nid in self.slow_brain_pool + self.available_cloud_nodes:
            if nid and not is_local_mlx_node(nid):
                return nid
        return None

    async def _call_single_bee(
        self,
        *,
        bee_id: str,
        model_id: str,
        track: str,
        role_slice: str,
        info_slice: str,
        stance: str,
        temperature: Optional[float] = None,
        upstream_cards: Optional[List[Dict[str, Any]]] = None,
        base_system_prompt: str = "",
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Execute ONE logical bee with completely isolated messages context, mandatory ResNet residual
        intent anchor, per-track falsification refractory blacklist, and stance temperature."""
        self._assert_constitution_budget()
        self._assert_bbb_allowed(model_id)

        st = str(stance or "explore").strip().lower()
        if st not in VALID_STANCES:
            st = "explore"
        eff_temp = resolve_stance_temperature(st, temperature)

        sys_parts: List[str] = []
        # Dual-layer order injection: top-pin active user quality/format/redline orders into EVERY bee!
        if self.bee_orders_block:
            sys_parts.append(self.bee_orders_block)
        sys_parts.append(BEE_PRE_WORK_CONTRACT)
        sys_parts.append(STANCE_INSTRUCTIONS[st])
        if role_slice:
            sys_parts.append(f"【逻辑蜂职责切片】bee_id={bee_id} · track={track} · {role_slice}")
        if base_system_prompt:
            sys_parts.append(base_system_prompt)
        bee_system = "\n\n".join(sys_parts)

        # Build isolated user prompt (NEVER leaks peers' raw reasoning):
        # 1) Mandatory ResNet Residual Intent Anchor (prevents multi-hop drift!)
        # 2) Per-track Falsification Refractory Blacklist (prevents repeating vetoed errors!)
        # 3) Upstream qualified high-confidence epitope cards (from depends_on tracks only)
        # 4) Bee's dedicated info_slice
        prompt_parts: List[str] = []
        anchor = self.original_intent_anchor or clean_evidence_payload(info_slice, safety_ceiling=220)
        if anchor:
            prompt_parts.append(
                f"【原始意图残差锚点 (ResNet Residual · 严禁偏离用户最初核心诉求)】\n{anchor}"
            )
        refractory_items = self.dish.get_refractory_blacklist(track)
        if refractory_items:
            ref_lines = [f"- ❌ {item}" for item in refractory_items[-5:]]
            prompt_parts.append(
                f"【本赛道证伪不应期黑名单 (track={track} · 严禁重复提出以下已被红牌否决的方案)】\n"
                + "\n".join(ref_lines)
            )
        if upstream_cards:
            up_lines = [
                f"- [{c.get('track', 'main')}/{c.get('id')}] ({c.get('type')}, C={c.get('concentration')}): {c.get('payload')}"
                for c in upstream_cards
            ]
            prompt_parts.append("【上游赛道高浓度证据卡片（仅传表位，零无关废话）】\n" + "\n".join(up_lines))
        prompt_parts.append(str(info_slice or "").strip())
        bee_prompt = "\n\n".join(p for p in prompt_parts if p)

        # Physical execution split:
        # - Local MLX clones: strict time-sliced serial context switching on single instance (history_messages=[])
        # - Cloud clones/nodes: executed directly (concurrent when gathered via asyncio.gather)
        if is_local_mlx_node(model_id):
            async with self.local_serial_lock:
                local_kw: Dict[str, Any] = {"node_id": model_id, "history_messages": []}
                try:
                    sig = inspect.signature(self.adapter.call_local_mlx)
                    params = sig.parameters
                    has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                    if "temperature" in params or has_vkw:
                        local_kw["temperature"] = eff_temp
                    if images and ("images" in params or has_vkw):
                        local_kw["images"] = images
                except Exception:
                    pass
                res = await self.adapter.call_local_mlx(
                    prompt=bee_prompt,
                    system_prompt=bee_system,
                    settings=self.settings,
                    **local_kw,
                )
        else:
            cloud_kw: Dict[str, Any] = {"history_messages": []}
            try:
                sig = inspect.signature(self.adapter.call_cloud_node)
                params = sig.parameters
                has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if "max_tokens" in params or has_vkw:
                    cloud_kw["max_tokens"] = BRAINSTEM_CONSTITUTION.cloud_max_tokens
                if "temperature" in params or has_vkw:
                    cloud_kw["temperature"] = eff_temp
                if images and ("images" in params or has_vkw):
                    cloud_kw["images"] = images
                if documents and ("documents" in params or has_vkw):
                    cloud_kw["documents"] = documents
            except Exception:
                pass
            res = await self.adapter.call_cloud_node(
                node_id=model_id,
                prompt=bee_prompt,
                system_prompt=bee_system,
                settings=self.settings,
                **cloud_kw,
            )

        self.spent_cny = round(self.spent_cny + float(res.cost_cny or 0.0), 6)
        self.turn_tokens += max(0, int(res.tokens_est or 0))

        card_meta, clean_body = extract_bee_card_and_artifact(res.content, fallback_stance=st)
        artifact_id: Optional[str] = None
        if res.ok and clean_body.strip():
            artifact_id = self.dish.store_artifact(
                clean_body,
                node_id=model_id,
                bee_id=bee_id,
                track=track,
                role_slice=role_slice,
                stance=st,
                latency_ms=res.latency_ms,
                cost_cny=res.cost_cny,
                tokens_est=res.tokens_est,
            )

        init_c = 0.48 if (res.ok and card_meta["type"] in ("hypothesis", "evidence")) else (0.75 if card_meta["type"] == "veto" else 0.40)
        card = self.dish.emit_card(
            card_type=card_meta["type"],
            payload=card_meta["payload"] if res.ok else f"节点调用失败: {res.error or 'unavailable'}",
            concentration=init_c if res.ok else 0.0,
            self_fit=card_meta["self_fit"] if res.ok else {"capable": False, "gap": str(res.error or "call_failed")},
            artifact_id=artifact_id,
            bee_id=bee_id,
            model_id=model_id,
            track=track,
        )

        rec = {
            "bee_id": bee_id,
            "model_id": model_id,
            "track": track,
            "role_slice": role_slice,
            "stance": st,
            "temperature": eff_temp,
            "card": card,
            "artifact_id": artifact_id,
            "result": res,
        }
        self.bee_records.append(rec)
        return rec

    async def spawn_bee(
        self,
        bee_id: str,
        model_id: str,
        track: str = "main",
        role_slice: str = "",
        info_slice: str = "",
        stance: BeeStance = "explore",
        temperature: Optional[float] = None,
        *,
        upstream_cards: Optional[List[Dict[str, Any]]] = None,
        base_system_prompt: str = "",
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Tool 1: Spawn a single logical bee (respects max-5-bees-per-turn constitution lock)."""
        if self.bees_spawned >= BRAINSTEM_CONSTITUTION.max_bees_per_turn:
            raise BrainstemFuseError(
                f"脑干宪法逻辑蜂上限触发：单轮最多唤醒 {BRAINSTEM_CONSTITUTION.max_bees_per_turn} 只逻辑蜂"
            )
        self.bees_spawned += 1
        return await self._call_single_bee(
            bee_id=bee_id,
            model_id=model_id,
            track=track,
            role_slice=role_slice,
            info_slice=info_slice,
            stance=stance,
            temperature=temperature,
            upstream_cards=upstream_cards,
            base_system_prompt=base_system_prompt,
            images=images,
            documents=documents,
        )

    async def spawn_bees_parallel(
        self,
        bee_specs: List[Dict[str, Any]],
        *,
        base_system_prompt: str = "",
        images: Optional[List[Dict[str, str]]] = None,
        documents: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        """Physically concurrent batch spawn via `asyncio.gather` with strict view isolation.

        - Cloud bees (including multiple clones of the SAME `model_id`) run in true physical parallel.
        - Local MLX clones automatically time-slice serially via `self.local_serial_lock` without
          reloading model weights.
        """
        remaining_slots = max(0, BRAINSTEM_CONSTITUTION.max_bees_per_turn - self.bees_spawned)
        batch = list(bee_specs or [])[:remaining_slots]
        if not batch:
            return []

        coros = []
        for idx, sp in enumerate(batch, start=1):
            mid = str(sp.get("model_id") or self.thalamus_node).strip()
            st = str(sp.get("stance") or "explore").strip().lower()
            bid = str(sp.get("bee_id") or f"{mid}#{st}_{self.bees_spawned + idx}").strip()
            trk = str(sp.get("track") or "main").strip() or "main"
            role = str(sp.get("role_slice") or "").strip()
            info = str(sp.get("info_slice") or "").strip()
            temp = sp.get("temperature")
            up_cards = sp.get("upstream_cards")
            if up_cards is None:
                deps = list((self.dish.tracks.get(trk) or {}).get("depends_on") or [])
                if deps:
                    up_cards = self.dish.get_upstream_evidence_cards(deps)
            coros.append(
                self.spawn_bee(
                    bee_id=bid,
                    model_id=mid,
                    track=trk,
                    role_slice=role,
                    info_slice=info,
                    stance=st,  # type: ignore[arg-type]
                    temperature=temp,
                    upstream_cards=up_cards,
                    base_system_prompt=base_system_prompt,
                    images=images,
                    documents=documents,
                )
            )
        results = await asyncio.gather(*coros, return_exceptions=True)
        out: List[Dict[str, Any]] = []
        for item in results:
            if isinstance(item, (BBBNetworkBlockedError, BrainstemFuseError)):
                raise item
            if isinstance(item, dict):
                out.append(item)
        return out

    def update_field(
        self,
        card_id: str,
        action: Literal["confirm", "veto", "inhibit", "boost", "objective_pass"],
        reason: str = "",
        *,
        actor_bee_id: str = "thalamus",
        actor_model_id: str = "",
        actor_stance: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Tool 2: Read/write synaptic concentration dish, lateral inhibition, and same/cross weighting."""
        trust = float((self.weights.get("node_trust") or {}).get(actor_model_id or actor_bee_id, 0.85))
        return self.dish.update_field(
            card_id=card_id,
            action=action,
            reason=reason,
            actor_bee_id=actor_bee_id,
            actor_model_id=actor_model_id,
            actor_stance=actor_stance,
            trust=trust,
            cost_penalty=min(1.0, self.spent_cny / max(self.budget_limit_cny, 1e-6)),
        )

    async def wake_system2(
        self,
        card_id: str,
        gap: str,
        *,
        original_prompt: str,
        base_system_prompt: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Tool 3: Wake a cloud slow-thinking outer brain when local thalamus sees a gap or help card."""
        target = self._pick_default_slow_brain()
        if not target:
            return None
        self._assert_bbb_allowed(target)
        ref_card = self.dish.cards.get(card_id) or {}
        trk = str(ref_card.get("track") or "main")
        ref_art = self.dish.get_artifact(str(ref_card.get("artifact_id") or ""))
        draft_snippet = str(ref_art.get("content") or "")[:36000] if ref_art else ""

        info_slice = (
            f"【原始需求】\n{original_prompt}\n\n"
            f"【丘脑唤醒慢思考外脑 · 缺口说明】{gap}\n"
            + (f"【关联卡片表位】{ref_card.get('payload', '')}\n" if ref_card else "")
            + (f"【关联标本草稿（供直接补全/终审）】\n{draft_snippet}\n" if draft_snippet else "")
            + "\n请直接补齐缺口并输出完整、独立、可直接交付的最终成品正文："
        )
        rec = await self.spawn_bee(
            bee_id=f"{target}#system2_{self.bees_spawned + 1}",
            model_id=target,
            track=trk,
            role_slice="云端慢思考外脑接管与终审",
            info_slice=info_slice,
            stance="verify",
            temperature=0.1,
            base_system_prompt=base_system_prompt,
        )
        # Cross-vendor confirmation lifts concentration across firing threshold if valid
        if rec["result"].ok and rec["card"]["type"] in ("hypothesis", "evidence"):
            self.update_field(
                rec["card"]["id"],
                "objective_pass",
                reason=f"System-2 ({target}) 补齐缺口并完成校验",
                actor_bee_id=rec["bee_id"],
                actor_model_id=target,
                actor_stance="verify",
            )
        return rec

    def deliver(self, artifact_id: Optional[str] = None) -> Dict[str, Any]:
        """Tool 4: Retrieve full deliverable(s) directly from specimen drawer (Direct Delivery Gate)."""
        if artifact_id:
            art = self.dish.get_artifact(artifact_id)
            if art and str(art.get("content") or "").strip():
                node_id = str(art.get("node_id") or "")
                direct_gate = (not self.local_only_locked) and is_strong_cloud_delivery_node(node_id)
                return {
                    "ok": True,
                    "content": str(art["content"]).strip(),
                    "artifact_id": artifact_id,
                    "node_id": node_id,
                    "direct_delivery_gate": direct_gate,
                    "tracks_manifest": [{"track": art.get("track", "main"), "artifact_id": artifact_id, "node_id": node_id}],
                }

        assembled, manifest = self.dish.assemble_track_deliverables()
        if assembled:
            last_node = str(manifest[-1].get("node_id") or "") if manifest else ""
            direct_gate = (not self.local_only_locked) and (
                is_strong_cloud_delivery_node(last_node)
                or any(is_flagship_cloud_node(str(m.get("node_id") or "")) for m in manifest)
            )
            return {
                "ok": True,
                "content": assembled,
                "artifact_id": manifest[-1].get("artifact_id") if manifest else None,
                "node_id": last_node,
                "direct_delivery_gate": direct_gate,
                "tracks_manifest": manifest,
            }

        return {
            "ok": False,
            "content": "",
            "artifact_id": None,
            "node_id": "",
            "direct_delivery_gate": False,
            "tracks_manifest": [],
        }

    async def consult_thalamus_for_commands(
        self,
        *,
        prompt: str,
        round_num: int,
        base_system_prompt: str = "",
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Ask local thalamus for JSON tool commands with 2-strike cloud System-2 fallback."""
        epitopes = self.dish.list_epitopes()
        ready_tracks = self.dish.get_ready_tracks()
        enabled_pool = list(dict.fromkeys(self.available_cloud_nodes + self.available_local_nodes))

        sys_parts: List[str] = []
        if self.thalamus_orders_block:
            sys_parts.append(self.thalamus_orders_block)
        sys_parts.append(
            "你是 Kanade 突触蜂群的本地丘脑节点（关联中枢）。你拥有完全的关联权限，可自由调用任意启用模型或同模型分身。\n"
            "可用工具（请只输出合法 JSON `{\"actions\": [...]}`）：\n"
            "1) spawn_bee(bee_id, model_id, track, role_slice, info_slice, stance, temperature)\n"
            "2) update_field(card_id, action, reason)\n"
            "3) wake_system2(card_id, gap)\n"
            "4) deliver(artifact_id)"
        )
        thalamus_sys = "\n\n".join(sys_parts)
        thalamus_prompt = (
            f"第 {round_num}/{BRAINSTEM_CONSTITUTION.max_evolution_rounds} 轮演化\n"
            f"可用蜂群成员（平等可选，支持同模型多 bee_id 分身）：{enabled_pool}\n"
            f"待推进赛道：{json.dumps(ready_tracks, ensure_ascii=False)}\n"
            f"当前培养皿卡片表位：{json.dumps(epitopes, ensure_ascii=False)}\n"
            f"用户任务：{prompt[:800]}\n"
            "请输出本轮工具指令 JSON："
        )

        # Try local thalamus up to 2 consecutive parse attempts before cloud System-2 fallback
        while self.thalamus_parse_failures < BRAINSTEM_CONSTITUTION.thalamus_max_parse_failures:
            res = await self.adapter.call_local_mlx(
                prompt=thalamus_prompt,
                system_prompt=thalamus_sys,
                settings=self.settings,
                max_tokens=360,
                node_id=self.thalamus_node,
            )
            if not res.ok:
                self.thalamus_parse_failures += 1
                if self.local_only_locked:
                    break
                continue
            ok, cmds, _err = parse_thalamus_tool_commands(res.content)
            if ok:
                self.thalamus_parse_failures = 0
                return cmds, f"thalamus:{self.thalamus_node}"
            self.thalamus_parse_failures += 1

        # 2-strike fallback: in non-offline mode, hand over seamlessly to cloud System-2 outer brain!
        if not self.local_only_locked:
            fallback_cloud = self._pick_default_slow_brain()
            if fallback_cloud:
                self.cloud_takeover_used = True
                self.dish._record_ecg(
                    kind="fallback",
                    card_id="thalamus",
                    text=f"[丘脑容错接管] 本地连续 {self.thalamus_parse_failures} 次指令解析失败 → 自动唤醒 {fallback_cloud} 接管",
                    concentration=0.5,
                )
                return [
                    {
                        "tool": "spawn_bee",
                        "args": {
                            "bee_id": f"{fallback_cloud}#takeover_1",
                            "model_id": fallback_cloud,
                            "track": ready_tracks[0]["track"] if ready_tracks else "main",
                            "role_slice": "云端外脑容错接管并完整交付",
                            "info_slice": prompt,
                            "stance": "synthesize",
                            "temperature": 0.3,
                        },
                    }
                ], f"cloud_takeover:{fallback_cloud}"

        # Offline deterministic fallback when local_only_locked
        return [
            {
                "tool": "spawn_bee",
                "args": {
                    "bee_id": f"{self.thalamus_node}#offline_1",
                    "model_id": self.thalamus_node,
                    "track": ready_tracks[0]["track"] if ready_tracks else "main",
                    "role_slice": "纯本地离线直出",
                    "info_slice": prompt,
                    "stance": "synthesize",
                    "temperature": 0.3,
                },
            }
        ], f"offline_fallback:{self.thalamus_node}"

    async def run_thalamocortical_planning(
        self,
        *,
        prompt: str,
        context_chars: int = 0,
        default_rhythm: Optional[str] = None,
        available_rhythms: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """3-Tier Thalamocortical Loop (混合丘脑：本地 4B 丘脑 + 云端轻量皮层联合调度).

        Tier 1 (BBB Privacy Redline — Absolute Priority):
          - If `local_only_locked` or `cloud_cortex_node == "local_only"`, cloud cortex is
            physically blocked; 100% handled by local 4B thalamus only.
        Tier 2 (Local 4B Fast Path):
          - Regular non-offline tasks undergo Python objective complexity check + local 4B
            screening (`rhythm`, `complexity`, `thalamus_confidence`).
          - If clear, single-track, and `thalamus_confidence >= 0.65`: fast-path release, ¥0 cloud cost.
        Tier 3 (Upward Projection to Cloud Lightweight Cortex — Advisor-Only):
          - Triggered immediately on ANY of:
            * Objective complex vitals (multi-deliverable / cross-domain / long context);
            * Local 4B returns `thalamus_confidence < 0.65` or `needs_cortex_help=True`;
            * Single local 4B error / timeout / JSON parse failure (no waiting for 2 consecutive errors).
          - Cloud cortex outputs ONLY pure-JSON blueprint (`rhythm`, `tracks`, `depends_on`,
            initial `spawn_bees` + `info_slice`), strictly forbidden from writing task body.
          - Blueprint MUST pass Brainstem DAG cycle breaker & budget fuse; planning cost is
            counted into `self.spent_cny`, and ECG first line logs the joint planning trace.
        """
        rhythm_fallback = str(default_rhythm or self.active_pool or "engineering_build")
        rhythms_hint = list(available_rhythms or ["clinical_rigor", "engineering_build", "open_explore", "quick_qa"])
        enabled_pool = list(dict.fromkeys(self.available_cloud_nodes + self.available_local_nodes))

        sys_parts: List[str] = []
        if self.thalamus_orders_block:
            sys_parts.append(self.thalamus_orders_block)
        sys_parts.append(
            "你是 Kanade 的本地 4B 丘脑初筛中枢。请快速评估任务并只输出合法 JSON：\n"
            '{"rhythm":"节律ID","complexity":"simple|medium|complex","thalamus_confidence":0.0~1.0,'
            '"needs_cortex_help":false,"reason":"简短理由","tracks":[{"track":"main","goal":"主目标","depends_on":[]}],'
            '"spawn_bees":[{"model_id":"节点ID","track":"main","role_slice":"角色","info_slice":"聚焦切片","stance":"explore"}]}'
        )
        local_sys = "\n\n".join(sys_parts)
        local_prompt = (
            f"可选节律：{rhythms_hint}（当前默认：{rhythm_fallback}）\n"
            f"可用节点：{enabled_pool}\n"
            f"用户任务：{prompt[:1200]}\n"
            "请只输出纯 JSON 初筛结果（严禁撰写正文回答）："
        )

        # --- Tier 1: BBB Offline / Local-Only Hard Block ---
        if self.local_only_locked or self.cloud_cortex_node == "local_only":
            async with self.local_serial_lock:
                local_res = await self.adapter.call_local_mlx(
                    prompt=local_prompt,
                    system_prompt=local_sys,
                    settings=self.settings,
                    max_tokens=360,
                    node_id=self.thalamus_node,
                    temperature=0.1,
                )
            ok_local, parsed_local, err_local = (
                parse_thalamus_triage_json(local_res.content) if local_res.ok else (False, {}, local_res.error or "local_error")
            )
            tracks = parsed_local.get("tracks") if ok_local else [{"track": "main", "goal": "本地主交付", "depends_on": [], "required": True}]
            self.dish.register_tracks(tracks)
            blueprint = {
                "rhythm": (parsed_local.get("rhythm") or rhythm_fallback) if ok_local else rhythm_fallback,
                "tracks": list(self.dish.tracks.values()),
                "spawn_bees": (parsed_local.get("spawn_bees") if ok_local else []) or [
                    {
                        "bee_id": f"{self.thalamus_node}#main_1",
                        "model_id": self.thalamus_node,
                        "track": "main",
                        "role_slice": "纯本地丘脑直出",
                        "info_slice": prompt,
                        "stance": "synthesize",
                        "temperature": 0.3,
                    }
                ],
            }
            trace = {
                "route": "local_only_bbb" if self.local_only_locked else "local_only_config",
                "cortex_used": False,
                "cortex_node": None,
                "cortex_display": None,
                "thalamus_confidence": float(parsed_local.get("thalamus_confidence", 0.7)) if ok_local else 0.0,
                "escalation_reasons": [],
                "planning_cost_cny": 0.0,
                "planning_tokens": 0,
                "blueprint": blueprint,
                "broken_cycle_edges": list(self.dish.broken_cycle_edges),
                "ecg_header": None,
                "local_error": "" if ok_local else err_local,
            }
            self.thalamocortical_trace = trace
            return trace

        # --- Tier 2: Objective Complexity Check + Local 4B Fast Path ---
        obj_cx = assess_objective_complexity(prompt, context_chars=context_chars)
        escalation_reasons: List[str] = list(obj_cx.get("reasons") or [])
        thalamus_conf = 0.0
        local_parsed: Dict[str, Any] = {}

        if not obj_cx["is_complex"]:
            async with self.local_serial_lock:
                local_res = await self.adapter.call_local_mlx(
                    prompt=local_prompt,
                    system_prompt=local_sys,
                    settings=self.settings,
                    max_tokens=360,
                    node_id=self.thalamus_node,
                    temperature=0.1,
                )
            if not local_res.ok:
                escalation_reasons.append(f"本地丘脑调用异常/超时（{local_res.error or 'unreachable'}）")
            else:
                ok_parse, parsed, parse_err = parse_thalamus_triage_json(local_res.content)
                if not ok_parse:
                    escalation_reasons.append(f"本地丘脑单次 JSON 解析失败（{parse_err}）")
                else:
                    local_parsed = parsed
                    thalamus_conf = float(parsed.get("thalamus_confidence", 0.0))
                    if parsed.get("needs_cortex_help"):
                        escalation_reasons.append("本地丘脑主动请求云端皮层协助")
                    if thalamus_conf < THALAMUS_CONFIDENCE_THRESHOLD:
                        escalation_reasons.append(
                            f"本地丘脑置信度偏低（{thalamus_conf:.2f} < {THALAMUS_CONFIDENCE_THRESHOLD:.2f}）"
                        )
                    if parsed.get("complexity") == "complex" or len(parsed.get("tracks") or []) > 1:
                        escalation_reasons.append("本地丘脑判定为多赛道复杂任务")

            # Fast-Path Release: clear single-track & confidence >= 0.65 -> ¥0 cloud planning cost!
            if not escalation_reasons:
                tracks = local_parsed.get("tracks") or [{"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}]
                self.dish.register_tracks(tracks)
                blueprint = {
                    "rhythm": local_parsed.get("rhythm") or rhythm_fallback,
                    "tracks": list(self.dish.tracks.values()),
                    "spawn_bees": local_parsed.get("spawn_bees") or [],
                }
                trace = {
                    "route": "thalamus_fast_path",
                    "cortex_used": False,
                    "cortex_node": None,
                    "cortex_display": None,
                    "thalamus_confidence": thalamus_conf,
                    "escalation_reasons": [],
                    "planning_cost_cny": 0.0,
                    "planning_tokens": 0,
                    "blueprint": blueprint,
                    "broken_cycle_edges": list(self.dish.broken_cycle_edges),
                    "ecg_header": None,
                }
                self.thalamocortical_trace = trace
                return trace

        # --- Tier 3: Upward Projection to Cloud Lightweight Cortex (Advisor-Only) ---
        cortex_node = select_lightweight_cloud_cortex(
            self.available_cloud_nodes,
            cloud_cortex_node=self.cloud_cortex_node,
            slow_brain_pool=self.slow_brain_pool,
        )
        if not cortex_node:
            # No cloud cortex available -> stay local safely
            tracks = local_parsed.get("tracks") or [{"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}]
            self.dish.register_tracks(tracks)
            trace = {
                "route": "thalamus_fallback_no_cortex",
                "cortex_used": False,
                "cortex_node": None,
                "cortex_display": None,
                "thalamus_confidence": thalamus_conf,
                "escalation_reasons": escalation_reasons,
                "planning_cost_cny": 0.0,
                "planning_tokens": 0,
                "blueprint": {
                    "rhythm": local_parsed.get("rhythm") or rhythm_fallback,
                    "tracks": list(self.dish.tracks.values()),
                    "spawn_bees": local_parsed.get("spawn_bees") or [],
                },
                "broken_cycle_edges": list(self.dish.broken_cycle_edges),
                "ecg_header": None,
            }
            self.thalamocortical_trace = trace
            return trace

        # Brainstem Constitution guards: BBB + Budget Fuse
        self._assert_bbb_allowed(cortex_node)
        self._assert_constitution_budget()

        cortex_sys_parts: List[str] = []
        if self.thalamus_orders_block:
            cortex_sys_parts.append(self.thalamus_orders_block)
        cortex_sys_parts.append(
            "你是 Kanade 突触蜂群的「云端轻量协作皮层（复杂拆题参谋）」。\n"
            "【铁律】你只能输出纯 JSON 结构化调度蓝图（rhythm、tracks、depends_on、各 track 初始 spawn_bees 分配与 info_slice），"
            "**严禁顺带解题或生成任何任务正文内容**。"
        )
        cortex_prompt = (
            f"上行投射原因：{'；'.join(escalation_reasons)}\n"
            f"可选节律：{rhythms_hint}（当前默认：{rhythm_fallback}）\n"
            f"可用蜂群节点（平等可选，支持同模型分身）：{enabled_pool}\n"
            f"用户原始任务：\n{prompt[:2400]}\n\n"
            "请严格输出纯 JSON 调度蓝图（禁止任何正文解答）：\n"
            '{"rhythm":"节律ID","tracks":[{"track":"赛道ID","goal":"该赛道目标","depends_on":[]}],'
            '"spawn_bees":[{"bee_id":"model#track_1","model_id":"可用节点ID","track":"赛道ID",'
            '"role_slice":"角色分工","info_slice":"该蜂聚焦的子任务切片","stance":"explore|falsify|verify|synthesize"}]}'
        )

        cortex_res = await self.adapter.call_cloud_node(
            node_id=cortex_node,
            prompt=cortex_prompt,
            system_prompt="\n\n".join(cortex_sys_parts),
            settings=self.settings,
            max_tokens=900,
            temperature=0.1,
        )
        planning_cost = round(float(getattr(cortex_res, "cost_cny", 0.0) or 0.0), 6)
        planning_tokens = int(getattr(cortex_res, "tokens_est", 0) or 0)
        self.spent_cny = round(self.spent_cny + planning_cost, 6)
        self.turn_tokens += planning_tokens

        ok_bp, blueprint, bp_err = (
            parse_cortex_blueprint_json(cortex_res.content)
            if (cortex_res.ok and cortex_res.content.strip())
            else (False, {}, cortex_res.error or "empty_cortex_response")
        )
        if not ok_bp:
            blueprint = {
                "rhythm": rhythm_fallback,
                "tracks": [{"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}],
                "spawn_bees": [],
            }

        # Brainstem DAG validation & cycle breaker MUST run on the cloud blueprint!
        self.dish.register_tracks(blueprint["tracks"])
        blueprint["tracks"] = list(self.dish.tracks.values())
        if not blueprint.get("rhythm"):
            blueprint["rhythm"] = rhythm_fallback

        cortex_display = self.adapter.get_display_name(cortex_node)
        ecg_header = f"丘脑初筛 → 云端皮层联合排兵（{cortex_display}）"
        # Prepend to index 0 so Synaptic ECG ALWAYS displays this as its very first line
        self.dish.ecg_trace.insert(
            0,
            {
                "kind": "thalamocortical",
                "card_id": "cortex",
                "track": "main",
                "text": ecg_header,
                "concentration": 0.5,
                "ts": round(time.time(), 3),
            },
        )

        trace = {
            "route": "thalamocortical_joint",
            "cortex_used": True,
            "cortex_node": cortex_node,
            "cortex_display": cortex_display,
            "thalamus_confidence": thalamus_conf,
            "escalation_reasons": escalation_reasons,
            "planning_cost_cny": planning_cost,
            "planning_tokens": planning_tokens,
            "blueprint": blueprint,
            "blueprint_ok": ok_bp,
            "blueprint_error": "" if ok_bp else bp_err,
            "broken_cycle_edges": list(self.dish.broken_cycle_edges),
            "ecg_header": ecg_header,
        }
        self.thalamocortical_trace = trace
        return trace

    async def execute_tracks_with_dependencies(
        self,
        *,
        prompt: str,
        track_specs: List[Dict[str, Any]],
        model_for_explore: str,
        model_for_verify: Optional[str] = None,
        base_system_prompt: str = "",
    ) -> Dict[str, Any]:
        """Execute a single-track or multi-track DAG respecting `depends_on` & Brainstem Constitution.

        - Independent tracks run in physical parallel via `asyncio.gather`.
        - Dependent tracks wait for upstream tracks to qualify and automatically receive ONLY
          upstream high-confidence epitope cards (`get_upstream_evidence_cards`).
        - Each track can pair explore + verify bees (either cross-vendor or same-model clones).
        - Hard-capped at `MAX_EVOLUTION_ROUNDS` (3) & `MAX_BEES_PER_TURN` (5) & budget fuse.
        """
        self.dish.register_tracks(track_specs)
        completed_tracks: Set[str] = set()
        verify_model = model_for_verify or model_for_explore

        for rnd in range(1, BRAINSTEM_CONSTITUTION.max_evolution_rounds + 1):
            if self.dish.all_required_tracks_fired():
                break
            self.rounds_executed = rnd
            ready = self.dish.get_ready_tracks(completed_tracks=completed_tracks)
            if not ready:
                break

            # Spawn explore bees across all currently ready independent tracks concurrently
            batch_specs: List[Dict[str, Any]] = []
            for tmeta in ready:
                tid = tmeta["track"]
                deps = list(tmeta.get("depends_on") or [])
                up_cards = self.dish.get_upstream_evidence_cards(deps, min_concentration=0.45) if deps else []
                batch_specs.append(
                    {
                        "bee_id": f"{model_for_explore}#explore_{tid}",
                        "model_id": model_for_explore,
                        "track": tid,
                        "role_slice": tmeta.get("goal") or tid,
                        "info_slice": f"赛道目标：{tmeta.get('goal') or tid}\n\n原始任务：\n{prompt}",
                        "stance": "explore",
                        "temperature": 0.7,
                        "upstream_cards": up_cards,
                    }
                )
            recs = await self.spawn_bees_parallel(batch_specs, base_system_prompt=base_system_prompt)

            # Independent confirmation / verification wave (cross-vendor or same-model verify clone)
            verify_specs: List[Dict[str, Any]] = []
            rec_by_track: Dict[str, Dict[str, Any]] = {}
            for rec in recs:
                trk = rec["track"]
                rec_by_track[trk] = rec
                if rec["result"].ok and rec["card"]["type"] in ("hypothesis", "evidence"):
                    if self.bees_spawned + len(verify_specs) < BRAINSTEM_CONSTITUTION.max_bees_per_turn:
                        art = self.dish.get_artifact(str(rec["artifact_id"] or ""))
                        draft_text = str(art.get("content") or "")[:36000] if art else ""
                        verify_specs.append(
                            {
                                "bee_id": f"{verify_model}#verify_{trk}",
                                "model_id": verify_model,
                                "track": trk,
                                "role_slice": f"独立核验与终审 ({trk})",
                                "info_slice": (
                                    f"请独立核验以下赛道「{trk}」初稿并输出完整修正成品（发现硬伤立即发 veto 红牌）：\n\n{draft_text}"
                                ),
                                "stance": "verify",
                                "temperature": 0.1,
                            }
                        )
            if verify_specs:
                v_recs = await self.spawn_bees_parallel(verify_specs, base_system_prompt=base_system_prompt)
                for vrec in v_recs:
                    trk = vrec["track"]
                    orig = rec_by_track.get(trk)
                    if vrec["result"].ok and vrec["card"]["type"] != "veto":
                        # Confirm both the verified card (lifting it over 0.8) and original card
                        if orig:
                            self.update_field(
                                orig["card"]["id"],
                                "confirm",
                                reason=f"{vrec['bee_id']} 核验通过",
                                actor_bee_id=vrec["bee_id"],
                                actor_model_id=vrec["model_id"],
                                actor_stance="verify",
                            )
                        self.update_field(
                            vrec["card"]["id"],
                            "confirm",
                            reason="双视角核验收敛",
                            actor_bee_id=orig["bee_id"] if orig else "thalamus",
                            actor_model_id=orig["model_id"] if orig else "",
                            actor_stance="verify",
                        )
                        # Second confirmation step if same-model alpha_same_model needs objective pass to cross 0.8
                        if float(self.dish.cards[vrec["card"]["id"]]["concentration"]) < self.dish.firing_threshold:
                            self.update_field(
                                vrec["card"]["id"],
                                "objective_pass",
                                reason="结构完整度客观核验通过",
                                actor_bee_id="verifier",
                                actor_model_id=vrec["model_id"],
                                actor_stance="verify",
                            )
                        completed_tracks.add(trk)
                    elif vrec["card"]["type"] == "veto" and orig:
                        self.update_field(
                            orig["card"]["id"],
                            "veto",
                            reason=vrec["card"]["payload"],
                            actor_bee_id=vrec["bee_id"],
                            actor_model_id=vrec["model_id"],
                            actor_stance="falsify",
                        )
            else:
                for trk, rec in rec_by_track.items():
                    if rec["result"].ok:
                        completed_tracks.add(trk)

            self.dish.evaporate_unreinforced()

        delivery = self.deliver()
        return {
            "delivery": delivery,
            "ecg_lines": self.dish.get_compact_ecg_lines(max_lines=5),
            "epitopes": self.dish.list_epitopes(),
            "stalemate": self.dish.detect_mutual_veto_stalemate(),
            "spent_cny": self.spent_cny,
            "turn_tokens": self.turn_tokens,
            "bees_spawned": self.bees_spawned,
            "rounds_executed": self.rounds_executed,
            "bee_records": self.bee_records,
        }
