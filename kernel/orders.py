"""Physician Orders, Consultative Order Dialog & Model-Agnostic Brain Specialization (v0.2.3).

Design Principles:
1. Immediate Human Sovereignty (No Self-Approval):
   - Orders issued directly by the human physician take effect IMMEDIATELY — never sent to
     the AI's pending approval queue. Every active order can be stopped ("停嘱") in 1 click.
   - Two clinical scopes:
     * `standing`: long-term order persisted in `data/physician_orders.json` (global or per-project).
     * `session`: temporary STAT order bound strictly to a `session_id` (cleared on new chat).
2. Model-Agnostic Local Brain Specialization (`data/brain_org_specialization.jsonl`):
   - Any local MLX model (Gemma 4 today, or any future MLX model) receives a live self-awareness
     ward summary (node latencies, adoption rates, active orders, recent pain lessons) and
     harvests every signed consultative order into a standardized specialization dataset.
3. 5-Layer Cloud Consultation Security Guardrails (when optionally inviting a cloud advisor):
   - Explicit opt-in only (`consult_cloud=True`), physically blocked when `local_only_locked`.
   - Strict allowlist desensitized brief: strips `mem_private.json` fingerprints, API keys,
     local filesystem paths, localhost/IP endpoints, and raw conversation transcripts.
   - Cloud advisor output is READ-ONLY advisory text — NEVER mutates `rules.json`, `settings.json`,
     plugin permissions, or BBB/budget fuses.
   - Local brain translates advice into a structured draft card respecting 16GB & budget redlines.
   - Transparent `cloud_security_audit` receipt returned on every cloud consultation.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from kernel.config import DATA_DIR, KernelSettings, load_settings
from kernel.doctors_adapter import DoctorsAdapter
from kernel.evolution import get_routing_weights, list_playbook
from kernel.memory import assert_cloud_payload_clean, sanitize_for_cloud
from kernel.pacemaker_rl import preview_pacemaker_rule_update
from kernel.registry import find_nodes_by_role, list_registry_nodes

ORDERS_PATH = DATA_DIR / "physician_orders.json"
ORDERS_JSON_PATH = DATA_DIR / "orders.json"
BRAIN_SPECIALIZATION_PATH = DATA_DIR / "brain_org_specialization.jsonl"

OrderScope = Literal["standing", "session"]

# Sensitive path / localhost / secret patterns scrubbed before any cloud advisor call
_LOCAL_PATH_RE = re.compile(r"(/Users/[^\s\"'<>]+|/home/[^\s\"'<>]+|[A-Za-z]:\\[^\s\"'<>]+|~/[^\s\"'<>]+)")
_LOCALHOST_RE = re.compile(r"\b(?:https?://)?(?:127\.0\.0\.1|localhost|0\.0\.0\.0)(?::\d+)?(?:/[^\s\"']*)?\b", re.IGNORECASE)
_ENV_VAR_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}_(?:API_KEY|SECRET|TOKEN|PASSWORD)\b")
_INTERNAL_JARGON_MAP = {
    "血脑屏障": "隐私脱敏策略",
    "BBB": "隐私脱敏",
    "单载玻片交付": "结构化精炼交付",
    "ATP 预算": "费用上限",
    "¥0.050 预算": "低成本预算",
    "mem_private.json": "[本地私密存储]",
    ".env": "[环境变量配置]",
}


def ensure_order_files() -> None:
    ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ORDERS_PATH.exists():
        if ORDERS_JSON_PATH.exists() and ORDERS_PATH.parent == ORDERS_JSON_PATH.parent:
            ORDERS_PATH.write_text(ORDERS_JSON_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            ORDERS_PATH.write_text("[]", encoding="utf-8")
    if not BRAIN_SPECIALIZATION_PATH.exists():
        BRAIN_SPECIALIZATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        BRAIN_SPECIALIZATION_PATH.write_text("", encoding="utf-8")


def _read_orders() -> List[Dict[str, Any]]:
    ensure_order_files()
    try:
        data = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_orders(items: List[Dict[str, Any]]) -> None:
    ensure_order_files()
    serialized = json.dumps(items, ensure_ascii=False, indent=2)
    ORDERS_PATH.write_text(serialized, encoding="utf-8")
    # Mirror to canonical `orders.json` in the same data directory
    try:
        sibling = ORDERS_PATH.parent / "orders.json"
        sibling.write_text(serialized, encoding="utf-8")
    except Exception:
        pass


def parse_order_directives(text: str) -> Dict[str, Any]:
    """Deterministically compile natural-language physician order into executable routing directives."""
    low = (text or "").lower()
    reg_nodes = list_registry_nodes()
    known_nodes = [n.id for n in reg_nodes]
    vertex_nodes = [n.id for n in reg_nodes if n.provider_type == "vertex_ai"]
    claude_nodes = [
        n.id
        for n in reg_nodes
        if n.provider_type == "vertex_ai"
        and (n.vertex_publisher == "anthropic" or "claude" in (n.model_id or "").lower() or "claude" in n.id.lower())
    ]

    prefer_nodes: List[str] = []
    avoid_nodes: List[str] = []

    alias_map: Dict[str, str] = {
        "gemma": "local_mlx",
        "gemma4": "local_mlx",
        "gemma 4": "local_mlx",
        "本地大脑": "local_mlx",
        "本地丘脑": "local_mlx",
        "本地模型": "local_mlx",
        "local_mlx": "local_mlx",
        "medgemma": "medgemma",
        "医学本地": "medgemma",
        "cf_opus": "cf_opus",
        "cloudflare opus": "cf_opus",
        "opus 5.6": "cf_opus",
        "cf_astra": "cf_astra",
        "cloudflare gpt-6.3 astra": "cf_astra",
        "gpt-6.3 astra": "cf_astra",
        "astra": "cf_astra",
        "vertex_gemini": "vertex_gemini",
        "gemini-helium": "vertex_gemini",
        "gemini helium": "vertex_gemini",
        "helium": "vertex_gemini",
        "gemini": "vertex_gemini",
        "vertex_claude_sonnet": "vertex_claude_sonnet",
        "claude sonnet": "vertex_claude_sonnet",
        "sonnet": "vertex_claude_sonnet",
        "vertex_claude_opus": "vertex_claude_opus",
        "claude opus": "vertex_claude_opus",
        "opus": "vertex_claude_opus",
        "vertex_claude_fable": "vertex_claude_fable",
        "claude fable": "vertex_claude_fable",
        "fable": "vertex_claude_fable",
        "deepseek": "deepseek",
        "kimi": "kimi",
        "mimo": "mimo",
        "mistral": "mistral",
        "minimax": "minimax",
    }
    # Dynamically register every node's id, display_name, and model_id from models_registry.json
    for n in reg_nodes:
        for cand in (n.id, n.display_name, n.model_id):
            key = str(cand or "").strip().lower()
            if len(key) >= 3 and key not in alias_map:
                alias_map[key] = n.id

    # Match longer aliases first to avoid partial collisions (e.g. "claude sonnet" before "sonnet")
    for alias, nid in sorted(alias_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        if nid not in known_nodes and nid not in ("local_mlx", "medgemma", "cf_opus", "cf_astra"):
            continue
        avoid_pat = rf"(?:不用|别用|禁用|去掉|排除|不要用|跳过|避开|避让)\s*{re.escape(alias)}"
        if re.search(avoid_pat, low):
            if nid not in avoid_nodes:
                avoid_nodes.append(nid)
        elif alias in low:
            if nid not in prefer_nodes:
                prefer_nodes.append(nid)

    # Group aliases: "claude" and "vertex" / "vertex ai"
    if claude_nodes:
        if re.search(r"(?:不用|别用|禁用|去掉|排除|不要用|跳过|避开|避让)\s*claude", low):
            for cid in claude_nodes:
                if cid not in avoid_nodes:
                    avoid_nodes.append(cid)
        elif "claude" in low and not any(c in prefer_nodes or c in avoid_nodes for c in claude_nodes):
            st_enabled = load_settings().enabled_nodes
            default_claude = next(
                (c for c in claude_nodes if st_enabled.get(c, False)),
                "vertex_claude_sonnet" if "vertex_claude_sonnet" in claude_nodes else claude_nodes[0],
            )
            prefer_nodes.append(default_claude)

    if vertex_nodes:
        if re.search(r"(?:不用|别用|禁用|去掉|排除|不要用|跳过|避开|避让)\s*vertex(?:\s*ai)?", low):
            for vid in vertex_nodes:
                if vid not in avoid_nodes:
                    avoid_nodes.append(vid)
        elif "vertex" in low and not any(v in prefer_nodes or v in avoid_nodes for v in vertex_nodes):
            st_enabled = load_settings().enabled_nodes
            active_v = [v for v in vertex_nodes if st_enabled.get(v, False)]
            for vid in (active_v or vertex_nodes[:1]):
                if vid not in prefer_nodes:
                    prefer_nodes.append(vid)

    # Parse conditional failover rules like "opus用不了就切换gpt" / "claude挂了换astra"
    fallback_map: Dict[str, str] = {}
    _alias_to_node = {
        "opus": "cf_opus",
        "cf_opus": "cf_opus",
        "claude": "cf_opus",
        "gpt": "cf_astra",
        "astra": "cf_astra",
        "cf_astra": "cf_astra",
        "gemini": "vertex_gemini",
        "vertex_gemini": "vertex_gemini",
        "deepseek": "deepseek",
        "kimi": "kimi",
        "mistral": "mistral",
        "minimax": "minimax",
        "mimo": "mimo",
    }
    m_fb = re.search(
        r"(cf_opus|cf_astra|vertex_gemini|opus|claude|gpt|astra|gemini|deepseek|kimi|mistral|minimax|mimo)"
        r"[^。；\n]{0,18}(?:用不了|不可用|失败|报错|挂了|拦截|超时|不行)[^。；\n]{0,14}(?:切换|换成|换用|切到|改用|转用|用|兜底)"
        r"[^a-zA-Z0-9_]{0,4}(cf_opus|cf_astra|vertex_gemini|opus|claude|gpt|astra|gemini|deepseek|kimi|mistral|minimax|mimo)",
        low,
    )
    if m_fb:
        src_n = _alias_to_node.get(m_fb.group(1), m_fb.group(1))
        dst_n = _alias_to_node.get(m_fb.group(2), m_fb.group(2))
        if src_n and dst_n and src_n != dst_n:
            fallback_map[src_n] = dst_n
            # Conditional failover is NOT a ban on the primary node; keep primary available!
            avoid_nodes = [n for n in avoid_nodes if n != src_n]
            if src_n not in prefer_nodes:
                prefer_nodes.append(src_n)

    # Remove any node that was explicitly avoided from prefer_nodes
    prefer_nodes = [n for n in prefer_nodes if n not in avoid_nodes]

    prefer_parallel_mode: Optional[str] = None
    if any(k in low for k in ("讨论并行", "讨论模式", "黑板讨论", "辩论", "discussion")):
        prefer_parallel_mode = "discussion"
    elif any(k in low for k in ("隔离并行", "隔离模式", "盲跑", "isolated")):
        prefer_parallel_mode = "isolated"

    require_local_distill = (
        any(k in low for k in ("本地蒸馏", "本地提纯", "本地汇总", "local_distill", "模型蒸馏", "蒸馏收口"))
        or bool(re.search(r"本地.{0,6}(?:蒸馏|提纯|汇总|收口)", low))
    )
    require_critique = any(k in low for k in ("挑刺", "审稿", "对抗审查", "critique"))
    force_hybrid_local_cloud = (
        any(k in low for k in ("本地+云端", "本地和云端", "本地api混合", "混编", "本地加入并行", "本地模型加进去"))
        or bool(re.search(r"本地.{0,6}(?:拉进|加入|并入|进入).{0,4}并行", low))
    )
    prefer_local_for_simple = any(k in low for k in ("简单题走本地", "简单任务走本地", "日常只走本地", "省钱优先", "优先本地"))

    return {
        "prefer_nodes": prefer_nodes,
        "avoid_nodes": avoid_nodes,
        "fallback_map": fallback_map,
        "prefer_parallel_mode": prefer_parallel_mode,
        "prefer_discussion": prefer_parallel_mode == "discussion",
        "prefer_isolated": prefer_parallel_mode == "isolated",
        "require_local_distill": require_local_distill,
        "require_critique": require_critique,
        "force_hybrid_local_cloud": force_hybrid_local_cloud,
        "include_local_in_parallel": force_hybrid_local_cloud,
        "prefer_local_for_simple": prefer_local_for_simple,
    }


_CONFLICT_TOPIC_BUCKETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("length", ("字以内", "字数", "不超过", "精简", "详细展开", "长文", "简短")),
    ("language", ("用英文", "用中文", "双语", "全英文", "全中文", "英文回答", "中文回答")),
    ("format", ("表格", "markdown", "json", "条列", "要点清单", "分点", "不要寒暄", "零寒暄")),
    ("style", ("学术", "通俗", "严谨", "口语", "顶刊")),
)


def _orders_conflict(new_order: Dict[str, Any], old_order: Dict[str, Any]) -> bool:
    """Detect whether a new user order conflicts with an existing active order in the same scope."""
    if old_order.get("scope", "standing") != new_order.get("scope", "standing"):
        return False
    if new_order.get("scope") == "session":
        if old_order.get("session_id") != new_order.get("session_id"):
            return False
    elif old_order.get("project_id", "global") != new_order.get("project_id", "global"):
        return False

    nd = new_order.get("directives") or {}
    od = old_order.get("directives") or {}

    # 1. Direct node polarity conflict (prefer <-> avoid on the same node)
    new_pref = set(nd.get("prefer_nodes") or [])
    new_avoid = set(nd.get("avoid_nodes") or [])
    old_pref = set(od.get("prefer_nodes") or [])
    old_avoid = set(od.get("avoid_nodes") or [])
    if (new_pref & old_avoid) or (new_avoid & old_pref):
        return True

    # 2. Parallel mode conflict (discussion <-> isolated)
    if nd.get("prefer_parallel_mode") and od.get("prefer_parallel_mode"):
        if nd["prefer_parallel_mode"] != od["prefer_parallel_mode"]:
            return True

    # 3. Same format / length / language / style constraint bucket conflict
    nt = str(new_order.get("content") or "").lower()
    ot = str(old_order.get("content") or "").lower()
    if nt == ot:
        return True
    for _bucket_name, kws in _CONFLICT_TOPIC_BUCKETS:
        if any(k in nt for k in kws) and any(k in ot for k in kws):
            return True
    return False


def _order_applies_to_bees(order_item: Dict[str, Any]) -> bool:
    """Determine if an order carries content quality, formatting, length, tone, or professional redlines."""
    content = str(order_item.get("content") or "").strip()
    low = content.lower()
    quality_cues = (
        "格式", "字数", "字以内", "不要寒暄", "零寒暄", "表格", "引用", "出处", "语言",
        "中文", "英文", "严谨", "顶刊", "禁忌", "统计", "fpr", "ppv", "不编造", "严禁",
        "必须", "不要", "始终", "优先展示", "代码", "完整", "可运行", "安全", "临床",
    )
    if any(k in low for k in quality_cues):
        return True
    # Also include general behavioral orders unless they are strictly pure node-routing directives
    d = order_item.get("directives") or {}
    is_pure_routing = bool(
        d.get("prefer_nodes")
        or d.get("avoid_nodes")
        or d.get("prefer_parallel_mode")
        or d.get("require_local_distill")
        or d.get("prefer_local_for_simple")
    )
    return not is_pure_routing


def issue_physician_order(
    *,
    content: str,
    scope: OrderScope = "standing",
    project_id: str = "global",
    session_id: Optional[str] = None,
    directives_override: Optional[Dict[str, Any]] = None,
    source: str = "direct_physician",
    consultation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Issue a human order with IMMEDIATE top-pinned effect and silent supersede-on-conflict (zero popups)."""
    clean = (content or "").strip()
    if not clean:
        raise ValueError("医嘱内容不能为空")
    if scope == "session" and not (session_id or "").strip():
        scope = "standing"

    directives = parse_order_directives(clean)
    if isinstance(directives_override, dict):
        for k, v in directives_override.items():
            if v is not None:
                directives[k] = v

    now = time.time()
    order = {
        "id": f"ord-{uuid.uuid4().hex[:8]}",
        "content": clean[:1000],
        "scope": scope,
        "project_id": project_id or "global",
        "session_id": (session_id or "").strip() if scope == "session" else None,
        "directives": directives,
        "active": True,
        "status": "active",
        "source": source,
        "created_at": now,
        "stopped_at": None,
        "superseded_ids": [],
    }

    items = _read_orders()
    superseded_ids: List[str] = []
    for old in items:
        is_old_active = bool(old.get("active", True)) and old.get("status", "active") not in ("stopped", "superseded")
        if not is_old_active:
            continue
        if _orders_conflict(order, old):
            old["active"] = False
            old["status"] = "superseded"
            old["superseded_by"] = order["id"]
            old["stopped_at"] = now
            superseded_ids.append(str(old.get("id") or ""))

    order["superseded_ids"] = superseded_ids
    items.insert(0, order)
    _write_orders(items[:100])

    record_brain_specialization_sample(
        user_intent=clean,
        final_order=order,
        consultation_context=consultation_context,
    )
    return order


def list_physician_orders(
    *,
    active_only: bool = True,
    project_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    items = _read_orders()
    out: List[Dict[str, Any]] = []
    sid_filter_supplied = session_id is not None
    sid = (session_id or "").strip()
    for it in items:
        is_active = bool(it.get("active", True)) and it.get("status", "active") not in ("stopped", "superseded")
        if active_only and not is_active:
            continue
        scope = it.get("scope", "standing")
        if scope == "session":
            if sid_filter_supplied and (not sid or it.get("session_id") != sid):
                continue
        else:
            if project_id and it.get("project_id") not in (project_id, "global", None):
                continue
        out.append(it)
    return out


def stop_physician_order(order_id: str) -> Dict[str, Any]:
    """Stop ("停嘱") an active physician order immediately."""
    items = _read_orders()
    for it in items:
        if it.get("id") == order_id:
            it["active"] = False
            it["status"] = "stopped"
            it["stopped_at"] = time.time()
            _write_orders(items)
            return it
    raise KeyError(f"未找到医嘱: {order_id}")


def delete_physician_order(order_id: str) -> bool:
    items = _read_orders()
    filtered = [it for it in items if it.get("id") != order_id]
    if len(filtered) == len(items):
        return False
    _write_orders(filtered)
    return True


def merge_active_order_directives(
    project_id: str = "global",
    session_id: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Return `(active_orders, merged_directives, formatted_prompt_block)` for router & planner."""
    active = list_physician_orders(active_only=True, project_id=project_id, session_id=session_id or "")
    merged: Dict[str, Any] = {
        "prefer_nodes": [],
        "avoid_nodes": [],
        "fallback_map": {},
        "prefer_parallel_mode": None,
        "prefer_discussion": False,
        "prefer_isolated": False,
        "require_local_distill": False,
        "require_critique": False,
        "force_hybrid_local_cloud": False,
        "include_local_in_parallel": False,
        "prefer_local_for_simple": False,
    }
    # Apply oldest-to-newest so newest order wins on single-value fields
    for ord_item in reversed(active):
        d = ord_item.get("directives") or {}
        for nid in d.get("prefer_nodes") or []:
            if nid not in merged["prefer_nodes"]:
                merged["prefer_nodes"].append(nid)
        for nid in d.get("avoid_nodes") or []:
            if nid not in merged["avoid_nodes"]:
                merged["avoid_nodes"].append(nid)
        if isinstance(d.get("fallback_map"), dict):
            merged["fallback_map"].update(d["fallback_map"])
        if d.get("prefer_parallel_mode"):
            merged["prefer_parallel_mode"] = d["prefer_parallel_mode"]
        for bkey in (
            "require_local_distill",
            "require_critique",
            "force_hybrid_local_cloud",
            "include_local_in_parallel",
            "prefer_local_for_simple",
        ):
            if d.get(bkey):
                merged[bkey] = True

    if merged["force_hybrid_local_cloud"] or merged["include_local_in_parallel"]:
        merged["force_hybrid_local_cloud"] = True
        merged["include_local_in_parallel"] = True
    merged["prefer_discussion"] = merged["prefer_parallel_mode"] == "discussion"
    merged["prefer_isolated"] = merged["prefer_parallel_mode"] == "isolated"
    merged["prefer_nodes"] = [n for n in merged["prefer_nodes"] if n not in merged["avoid_nodes"]]

    if not active:
        return [], merged, ""

    lines = []
    for it in active[:10]:
        tag = "临时医嘱" if it.get("scope") == "session" else "长期医嘱"
        lines.append(f"- [{tag}] {it.get('content', '')}")
    block = "【主治医师生效医嘱（最高优先级遵循）】\n" + "\n".join(lines)
    return active, merged, block


def build_dual_layer_orders_injection(
    project_id: str = "global",
    session_id: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str, str]:
    """Dual-layer top-pinned human order injection:
    - `thalamus_orders_block`: ALL active orders pinned at top of local thalamus prompt (routing/linking).
    - `bee_orders_block`: active content-quality, formatting, length, & professional redline orders
      pinned at top of EVERY awakened cloud/local bee's System Prompt.
    """
    active, merged, thalamus_block = merge_active_order_directives(
        project_id=project_id,
        session_id=session_id,
    )
    if not active:
        return [], merged, "", ""

    bee_lines: List[str] = []
    for it in active[:10]:
        if _order_applies_to_bees(it):
            tag = "临时红线" if it.get("scope") == "session" else "最高医嘱"
            bee_lines.append(f"- [{tag}] {it.get('content', '')}")
    bee_block = (
        "【人类最高主权医嘱（内容质量 / 格式 / 专业红线 · 严禁违背或稀释）】\n" + "\n".join(bee_lines)
        if bee_lines
        else ""
    )
    return active, merged, thalamus_block, bee_block


def build_local_ward_status_summary(project_id: str = "global", session_id: Optional[str] = None) -> Dict[str, Any]:
    """Model-agnostic real-time ward status snapshot fed to ANY local MLX brain."""
    reg_nodes = list_registry_nodes()
    live_enabled_map = load_settings().enabled_nodes or {}
    weights = get_routing_weights().get("edges", {})
    pm_preview = preview_pacemaker_rule_update()
    active_orders = list_physician_orders(active_only=True, project_id=project_id, session_id=session_id)
    recent_playbooks = list_playbook(limit=5)

    node_profiles: List[Dict[str, Any]] = []
    for n in reg_nodes:
        edge_stat = weights.get(f"local_mlx->{n.id}", {})
        eff_enabled = bool(live_enabled_map.get(n.id, n.enabled))
        node_profiles.append(
            {
                "id": n.id,
                "name": n.display_name,
                "provider_type": n.provider_type,
                "model_id": n.model_id,
                "tier": "local" if n.provider_type == "mlx_local" else "cloud",
                "enabled": eff_enabled,
                "role_tags": n.role_tags,
                "avg_latency_ms": edge_stat.get("avg_latency_ms", 0.0),
                "adoption_rate": edge_stat.get("adoption_rate", 0.5),
                "avg_cost_rmb": edge_stat.get("avg_cost_rmb", 0.0),
                "runs": edge_stat.get("runs", 0),
            }
        )

    enabled_local = [n["id"] for n in node_profiles if n["tier"] == "local" and n["enabled"]]
    enabled_cloud = [
        f"{n['id']}({n['model_id']})" if n.get("provider_type") == "vertex_ai" and n.get("model_id") else n["id"]
        for n in node_profiles
        if n["tier"] == "cloud" and n["enabled"]
    ]
    orders_preview = [f"{o['content'][:120]}" for o in active_orders[:8]]
    summary_lines = [
        f"可用本地节点: {', '.join(enabled_local) or '无'} | 可用云端节点: {', '.join(enabled_cloud) or '无'}",
        f"生效指令数: {len(active_orders)} 条" + (f" ({'；'.join(orders_preview[:4])})" if orders_preview else ""),
        f"起搏器统计: 总计 {pm_preview.get('total_episodes', 0)} 次，否决 {pm_preview.get('veto_count', 0)}，漂移 {pm_preview.get('drift_count', 0)}",
    ]

    return {
        "active_orders": [{"id": o["id"], "scope": o["scope"], "content": o["content"]} for o in active_orders[:12]],
        "summary_text": "\n".join(summary_lines),
        "nodes": node_profiles,
        "pacemaker_stats": {
            "total_episodes": pm_preview.get("total_episodes", 0),
            "veto_count": pm_preview.get("veto_count", 0),
            "overkill_count": pm_preview.get("overkill_count", 0),
            "drift_count": pm_preview.get("drift_count", 0),
            "avg_reward": pm_preview.get("avg_reward", 0.0),
        },
        "recent_lessons": [
            {"topic": p.get("topic", ""), "reason": p.get("failure_reason", ""), "strategy": p.get("improved_strategy", "")}
            for p in recent_playbooks
        ],
        "specialization_samples_count": count_brain_specialization_samples(),
    }


def build_safe_cloud_consult_brief(
    user_message: str,
    ward_status: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """5-Layer Security Guardrail: build a strictly allowlisted, desensitized cloud advisor brief.

    NEVER includes:
    - `mem_private.json` secrets (enforced via `sanitize_for_cloud` + `assert_cloud_payload_clean`),
    - API keys, env var names, local file paths, localhost/IP URLs,
    - raw conversation transcripts, or internal architecture jargon.
    Returns `(safe_brief, cloud_security_audit)`.
    """
    redaction_counts = {
        "bbb_private_and_keys": 0,
        "local_paths": 0,
        "localhost_urls": 0,
        "env_var_names": 0,
        "jargon_neutralized": 0,
    }

    def _scrub(raw: str) -> str:
        s, bbb_n = sanitize_for_cloud(raw or "", strict_reject=False)
        redaction_counts["bbb_private_and_keys"] += bbb_n
        s, n_path = _LOCAL_PATH_RE.subn("[LOCAL_PATH_REDACTED]", s)
        redaction_counts["local_paths"] += n_path
        s, n_host = _LOCALHOST_RE.subn("[LOCAL_ENDPOINT_REDACTED]", s)
        redaction_counts["localhost_urls"] += n_host
        s, n_env = _ENV_VAR_RE.subn("[ENV_VAR_REDACTED]", s)
        redaction_counts["env_var_names"] += n_env
        for k, repl in _INTERNAL_JARGON_MAP.items():
            if k in s:
                s = s.replace(k, repl)
                redaction_counts["jargon_neutralized"] += 1
        return s

    # Abstracted allowlisted telemetry ONLY (no raw transcripts, no private memory, no paths)
    slot_lines: List[str] = []
    for idx, n in enumerate(ward_status.get("nodes", []), start=1):
        if not n.get("enabled"):
            continue
        tier_label = "本地免费模型" if n["tier"] == "local" else "云端API模型"
        roles = ",".join(n.get("role_tags") or [])
        slot_lines.append(
            f"- 槽位{idx} ({n['id']}, {tier_label}, 标签={roles}): 均耗={n['avg_latency_ms']}ms, 采纳率={n['adoption_rate']}, 均费=¥{n['avg_cost_rmb']}"
        )

    pm = ward_status.get("pacemaker_stats") or {}
    safe_user_msg = _scrub(user_message[:800])
    safe_orders = [_scrub(str(o.get("content", ""))[:160]) for o in ward_status.get("active_orders", [])[:5]]

    brief_parts = [
        "【脱敏后的多模型协作槽位性能概览】",
        "\n".join(slot_lines) or "- 当前包含本地推理节点与若干云端推理节点",
        f"\n【近期调度统计（仅聚合指标）】总轨迹={pm.get('total_episodes', 0)}，漏幻觉告警={pm.get('veto_count', 0)}，过重开销反馈={pm.get('overkill_count', 0)}，上下文跑偏={pm.get('drift_count', 0)}",
    ]
    if safe_orders:
        brief_parts.append("\n【当前已生效的协作偏好（脱敏摘要）】\n" + "\n".join(f"- {o}" for o in safe_orders))
    brief_parts.append(
        "\n【用户协作组织诉求】\n"
        f"{safe_user_msg}\n\n"
        "请仅从多模型组织编排角度（串行/隔离并行/讨论并行/对抗挑刺/本地蒸馏）给出 2~3 条具体可执行的协作优化建议（260字内）。"
        "注意：你只提供只读参考建议，不直接修改任何系统配置。"
    )

    safe_brief = "\n".join(brief_parts)
    # Final hard BBB assertion (fails closed if any private memory fingerprint survived)
    assert_cloud_payload_clean(safe_brief)

    audit = {
        "cloud_consulted": True,
        "allowlist_only": True,
        "private_memory_excluded": True,
        "raw_transcripts_excluded": True,
        "read_only_advisory": True,
        "redactions": redaction_counts,
        "total_redactions": sum(redaction_counts.values()),
        "outbound_chars": len(safe_brief),
    }
    return safe_brief, audit


def _extract_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


async def consult_on_physician_order(
    *,
    message: str,
    conversation: List[Dict[str, str]],
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    project_id: str = "global",
    session_id: Optional[str] = None,
    consult_cloud: bool = False,
    cloud_advisor_node: str = "deepseek",
    local_only_locked: bool = False,
) -> Dict[str, Any]:
    """Consultative order dialog with the local MLX brain (+ optional security-gated cloud advisor).

    Returns a conversational reply + a structured `draft_order` card ready for 1-click immediate
    issuance by the human physician, plus transparent `cloud_security_audit`.
    """
    ward = build_local_ward_status_summary(project_id=project_id, session_id=session_id)
    orch_nodes = find_nodes_by_role("orchestrator", enabled_only=True)
    local_id = orch_nodes[0].id if orch_nodes else "local_mlx"

    cloud_advice_text = ""
    cloud_audit: Dict[str, Any] = {
        "cloud_consulted": False,
        "blocked_by_local_only": False,
        "private_memory_excluded": True,
        "read_only_advisory": True,
        "total_redactions": 0,
    }
    cloud_cost_cny = 0.0

    # Optional security-gated cloud advisor consultation
    if consult_cloud:
        if local_only_locked:
            cloud_audit["blocked_by_local_only"] = True
            cloud_audit["note"] = "当前处于 local_only 物理断网保护，已自动拦截云端参谋请求，保持 100% 纯本地商议。"
        else:
            safe_brief, cloud_audit = build_safe_cloud_consult_brief(message, ward)
            advisor_sys = (
                "你是资深多智能体系统编排参谋。只基于脱敏后的节点性能概览与协作诉求，"
                "给出客观、精炼的串并行混合组织建议（如本地+云端混编、隔离盲跑、黑板讨论、本地模型蒸馏）。"
            )
            c_res = await adapter.call_cloud_node(
                node_id=cloud_advisor_node,
                prompt=safe_brief,
                system_prompt=advisor_sys,
                settings=settings,
            )
            try:
                from kernel.billing import record_billing_entry
                record_billing_entry(
                    node_id=cloud_advisor_node,
                    cost_cny=c_res.cost_cny,
                    tokens_est=c_res.tokens_est,
                    source="order_consult_cloud",
                    is_local=False,
                )
            except Exception:
                pass
            cloud_cost_cny = c_res.cost_cny
            cloud_audit["advisor_node"] = cloud_advisor_node
            cloud_audit["cost_cny"] = c_res.cost_cny
            cloud_audit["latency_ms"] = c_res.latency_ms
            if c_res.ok and c_res.content.strip():
                cloud_advice_text = c_res.content.strip()[:1200]
            else:
                cloud_audit["advisor_error"] = c_res.error or "云端参谋不可用"

    # Build local brain prompt with dedicated UNTRUNCATED active_orders block + compact node telemetry
    active_orders_list = ward.get("active_orders") or []
    if active_orders_list:
        orders_lines = [
            f"- [{'临时' if o.get('scope') == 'session' else '长期'} · {o.get('id', '')}] {o.get('content', '')}"
            for o in active_orders_list[:12]
        ]
        active_orders_block = f"【当前已生效的核心指令 / 医嘱（共 {len(active_orders_list)} 条，必须完整知晓）】\n" + "\n".join(orders_lines)
    else:
        active_orders_block = "【当前已生效的核心指令 / 医嘱】\n- 暂无已生效指令"

    compact_nodes = [
        {
            "id": n["id"],
            "tier": n["tier"],
            "enabled": n["enabled"],
            "ms": n.get("avg_latency_ms", 0),
            "cost": n.get("avg_cost_rmb", 0.0),
        }
        for n in (ward.get("nodes") or [])
    ]
    ward_compact = json.dumps(
        {
            "nodes": compact_nodes,
            "pacemaker": ward.get("pacemaker_stats", {}),
            "recent_lessons": (ward.get("recent_lessons") or [])[:3],
        },
        ensure_ascii=False,
    )[:1800]
    cloud_block = f"\n【云端参谋只读参考建议（已由本地审核 16GB 与成本红线）】\n{cloud_advice_text}\n" if cloud_advice_text else ""

    local_sys = (
        "你是 Kanade（奏）的本地流动大脑（核心指挥与协作中枢）。"
        "你最熟悉本机所有本地 MLX 模型与云端 API 的实时表现、16GB 统一内存限制和省钱目标。"
        "你必须先仔细阅读下方【当前已生效的核心指令 / 医嘱】，准确知道用户已经下过哪些要求，绝不能说不知道。"
        "你正在和用户共商「核心指令 / 组织协作规则」。请用自然、坦诚、具体的中文回复讨论，"
        "并在末尾附一个 JSON 代码块给出可直接签发的指令草案：\n"
        '{"reply": "你的商议回复（结合真实节点数据与已生效指令给出建议或追问）", '
        '"draft_order": {"content": "一句清晰可执行的指令正文", "scope": "standing", '
        '"rationale": "为何建议如此组织"}}'
    )
    local_prompt = (
        f"{active_orders_block}\n\n"
        f"【实时算力与节点状态】\n{ward_compact}\n"
        f"{cloud_block}\n"
        f"【用户发言】\n{message}"
    )

    history_msgs = [
        {"role": m["role"], "content": str(m["content"])[:500]}
        for m in (conversation or [])[-8:]
        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
    ]

    local_res = await adapter.call_local_mlx(
        prompt=local_prompt,
        system_prompt=local_sys,
        settings=settings,
        max_tokens=700,
        node_id=local_id,
        history_messages=history_msgs or None,
    )

    reply_text = ""
    draft_content = message.strip()
    draft_scope: OrderScope = "session" if any(k in message for k in ("本轮", "本次", "这个对话", "临时")) else "standing"
    draft_rationale = "结合当前节点表现与 16GB 内存/成本红线拟定的可执行医嘱草案"

    if local_res.ok and local_res.content.strip():
        parsed = _extract_json_dict(local_res.content)
        if parsed:
            reply_text = str(parsed.get("reply") or "").strip()
            d_obj = parsed.get("draft_order")
            if isinstance(d_obj, dict):
                if str(d_obj.get("content") or "").strip():
                    draft_content = str(d_obj["content"]).strip()[:600]
                if d_obj.get("scope") in ("standing", "session"):
                    draft_scope = d_obj["scope"]
                if str(d_obj.get("rationale") or "").strip():
                    draft_rationale = str(d_obj["rationale"]).strip()[:200]
        if not reply_text:
            reply_text = local_res.content.strip()
    else:
        # Clean deterministic fallback when local MLX is offline
        enabled_local = [n["id"] for n in ward["nodes"] if n["tier"] == "local" and n["enabled"]]
        enabled_cloud = [n["id"] for n in ward["nodes"] if n["tier"] == "cloud" and n["enabled"]]
        reply_text = (
            f"（本地 MLX 当前离线，已由确定性住院总引擎接管商议）\n"
            f"当前可用本地节点：{', '.join(enabled_local) or 'local_mlx'}；可用云端节点：{', '.join(enabled_cloud[:4])}。\n"
            + (f"\n已综合云端参谋建议：\n{cloud_advice_text[:360]}\n" if cloud_advice_text else "")
            + f"\n我已把你的想法整理成下方「可执行医嘱草案」，你可以继续讨论微调，或直接点击签发立即生效。"
        )

    directives = parse_order_directives(draft_content)
    return {
        "reply": reply_text,
        "local_model_used": local_res.model_used if local_res.ok else "deterministic_fallback",
        "local_mlx_ok": local_res.ok,
        "cloud_advice": cloud_advice_text,
        "cloud_cost_cny": cloud_cost_cny,
        "cloud_security_audit": cloud_audit,
        "draft_order": {
            "content": draft_content,
            "scope": draft_scope,
            "rationale": draft_rationale,
            "directives": directives,
        },
        "ward_snapshot": ward,
    }


def record_brain_specialization_sample(
    *,
    user_intent: str,
    final_order: Dict[str, Any],
    consultation_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a model-agnostic organization/association specialization sample for future MLX LoRA."""
    ensure_order_files()
    sample = {
        "id": f"spec-{uuid.uuid4().hex[:10]}",
        "timestamp": time.time(),
        "task_type": "org_and_association_specialization",
        "user_intent": user_intent[:800],
        "cloud_advisor_used": bool((consultation_context or {}).get("cloud_consulted", False)),
        "cloud_advice_excerpt": str((consultation_context or {}).get("cloud_advice", ""))[:600],
        "target_order": {
            "content": final_order.get("content", ""),
            "scope": final_order.get("scope", "standing"),
            "directives": final_order.get("directives", {}),
        },
    }
    with BRAIN_SPECIALIZATION_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return sample


def count_brain_specialization_samples() -> int:
    ensure_order_files()
    return sum(1 for ln in BRAIN_SPECIALIZATION_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())


def list_brain_specialization_samples(limit: int = 30) -> List[Dict[str, Any]]:
    ensure_order_files()
    out: List[Dict[str, Any]] = []
    for ln in BRAIN_SPECIALIZATION_PATH.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return list(reversed(out))[:limit]
