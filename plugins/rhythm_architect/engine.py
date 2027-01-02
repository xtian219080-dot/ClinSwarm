"""Rhythm Architect (神经节律调谐器) — Core Pure-Python 0-Token Engine.

Strict architectural boundaries:
- Completely isolated inside `plugins/rhythm_architect/`; runtime state persists in
  `data/rhythm_architect_state.json` without polluting core microkernel files.
- Background sentinel monitoring NEVER mutates `synaptic_weights.json`.
- Creating a new rhythm in `synaptic_weights.json` happens ONLY through `approve_proposal()`
  when explicitly invoked by a human approval API request.
- Hard anti-overfitting & anti-annoyance redlines:
  * Total rhythms hard cap <= 8 (stops creating proposals and surfaces a calm merge/archive hint).
  * 30-turn silent cooldown after a user dismisses a proposal for a given trigger source.
"""

from __future__ import annotations

import copy
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kernel.config import DATA_DIR
from kernel.synaptic_evolution import (
    DEFAULT_NEUROMODULATOR_POOLS,
    MAX_TOTAL_RHYTHMS,
    POOL_LABELS,
    RHYTHM_DEFAULT_COLORS,
    add_custom_rhythm_pool,
    list_available_rhythms,
)

STATE_PATH = DATA_DIR / "rhythm_architect_state.json"

COOLDOWN_TURNS = 30
OSCILLATION_WINDOW = 10
OSCILLATION_MIN_FLIPS = 4
OSCILLATION_MIN_AVG_PAIN = 0.35
LOW_CONF_THRESHOLD = 0.60
LOW_CONF_MIN_HITS = 3
LOW_CONF_WINDOW = 8

# Low-saturation Morandi extended palette for newly approved custom rhythms
MORANDI_EXTENDED_PALETTE: List[str] = [
    "#7B6B8D",  # 灰紫丁香
    "#5D7A6E",  # 青苔灰绿
    "#9E6B6B",  # 烟熏豆沙
    "#6E8199",  # 雾海灰蓝
    "#A68B6B",  # 暖沙驼色
    "#6A7B76",  # 松烟黛绿
    "#8A7280",  # 暮霭藕荷
    "#738276",  # 苍柏浅灰
]

# Built-in lightweight intent feature cues + concise Chinese triage reasons
INTENT_LEXICON: Dict[str, Dict[str, Any]] = {
    "clinical_rigor": {
        "reason": "检测到临床/科研严谨求证意图",
        "cues": [
            "临床", "休克", "禁忌", "处方", "剂量", "病例", "病理", "分子机制", "审稿",
            "统计", "假阳性", "ppv", "fpr", "校准", "rct", "meta", "循证", "综述", "论文", "文献",
            "随机对照", "混杂偏倚", "诊断", "指南", "药理", "副作用", "双盲", "样本量", "置信区间",
        ],
    },
    "engineering_build": {
        "reason": "检测到前端/工程代码构建意图",
        "cues": [
            "html", "css", "canvas", "单文件", "网页", "前端", "仪表盘", "dashboard", "代码",
            "python", "javascript", "typescript", "架构", "重构", "api", "debug", "报错", "算法",
            "脚本", "sql", "交互页面", "可视化网页", "组件", "接口", "单元测试", "pytest", "fastapi",
        ],
    },
    "open_explore": {
        "reason": "检测到发散探索与灵感构思意图",
        "cues": [
            "脑暴", "头脑风暴", "创意", "新课题", "发散", "假设", "灵感", "多视角", "探索",
            "点子", "构思", "brainstorm", "ideation", "novel", "开放式", "破局", "设想", "故事", "策划",
        ],
    },
    "quick_qa": {
        "reason": "检测到日常轻量快答意图",
        "cues": [
            "什么是", "简述", "一句话", "翻译", "定义", "区别", "解释一下", "润色", "摘要", "总结一下",
        ],
    },
}

DEFAULT_PROJECT_RHYTHMS: Dict[str, str] = {
    "proj-clinswarm-core": "engineering_build",
    "proj-medical-lit": "clinical_rigor",
}

_STOP_TOKENS = {
    "请", "帮我", "一下", "一个", "这个", "那个", "关于", "如何", "怎么", "什么", "可以", "需要",
    "the", "and", "for", "with", "that", "this", "from", "into", "please", "help",
}


def _default_state() -> Dict[str, Any]:
    return {
        "enabled": True,
        "turn_counter": 0,
        "project_defaults": dict(DEFAULT_PROJECT_RHYTHMS),
        "override_lexicon": {},  # rhythm_id -> {token: weight}
        "override_history": [],
        "turn_telemetry": [],
        "proposals": [],
        "cooldowns": {},         # trigger_key -> cooldown_until_turn
        "capacity_notice": None,
        "updated_at": 0.0,
    }


def _extract_tokens(text: str) -> List[str]:
    """Extract lightweight Chinese 2-4 char chunks & ASCII words (0-token, deterministic)."""
    raw = str(text or "").strip().lower()
    if not raw:
        return []
    tokens: List[str] = []
    # ASCII keywords (len >= 3)
    for m in re.findall(r"[a-z][a-z0-9_+#-]{2,20}", raw):
        if m not in _STOP_TOKENS:
            tokens.append(m)
    # Chinese phrases (2-4 chars)
    for seg in re.findall(r"[\u4e00-\u9fff]{2,8}", raw):
        if seg not in _STOP_TOKENS:
            tokens.append(seg[:4])
            if len(seg) >= 4:
                tokens.append(seg[:2])
                tokens.append(seg[-2:])
    return list(dict.fromkeys(t for t in tokens if t and t not in _STOP_TOKENS))[:16]


def _pick_next_morandi_color(available_rhythms: List[Dict[str, Any]]) -> str:
    used = {str(r.get("color_hex") or "").upper() for r in (available_rhythms or [])}
    for hex_c in MORANDI_EXTENDED_PALETTE:
        if hex_c.upper() not in used:
            return hex_c
    return MORANDI_EXTENDED_PALETTE[len(used) % len(MORANDI_EXTENDED_PALETTE)]


def _count_sign_flips(deltas: List[float]) -> int:
    """Count strict positive <-> negative direction reversals in a sequence of deltas."""
    signs: List[int] = []
    for d in deltas:
        val = float(d or 0.0)
        if val > 1e-6:
            signs.append(1)
        elif val < -1e-6:
            signs.append(-1)
    flips = 0
    for i in range(1, len(signs)):
        if signs[i] != signs[i - 1]:
            flips += 1
    return flips


def _slugify_rhythm_id(base: str, existing_ids: set) -> str:
    clean = re.sub(r"[^a-z0-9_]+", "_", str(base or "").strip().lower()).strip("_")
    if not clean:
        clean = "custom_rhythm"
    if clean not in existing_ids:
        return clean
    idx = 2
    while f"{clean}_{idx}" in existing_ids:
        idx += 1
    return f"{clean}_{idx}"


class RhythmArchitectEngine:
    """Pluggable neuro-rhythm tuner with two-stage triage, 0-token sentinel, and human approval gate."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self._custom_state_path = state_path

    @property
    def state_path(self) -> Path:
        return self._custom_state_path if self._custom_state_path is not None else STATE_PATH

    def load_state(self) -> Dict[str, Any]:
        p = self.state_path
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            st = _default_state()
            st["updated_at"] = time.time()
            p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            return st
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = _default_state()
                merged.update(raw)
                if not isinstance(merged.get("project_defaults"), dict):
                    merged["project_defaults"] = dict(DEFAULT_PROJECT_RHYTHMS)
                return merged
        except Exception:
            pass
        return _default_state()

    def save_state(self, st: Dict[str, Any]) -> Dict[str, Any]:
        p = self.state_path
        p.parent.mkdir(parents=True, exist_ok=True)
        st["updated_at"] = time.time()
        # Keep bounded telemetry & override logs
        if isinstance(st.get("turn_telemetry"), list) and len(st["turn_telemetry"]) > 120:
            st["turn_telemetry"] = st["turn_telemetry"][-120:]
        if isinstance(st.get("override_history"), list) and len(st["override_history"]) > 80:
            st["override_history"] = st["override_history"][-80:]
        p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        return st

    def is_enabled(self) -> bool:
        return bool(self.load_state().get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        st = self.load_state()
        st["enabled"] = bool(enabled)
        self.save_state(st)
        return bool(st["enabled"])

    # ------------------------------------------------------------------
    # Project Default Rhythm Bindings (Project != Rhythm)
    # ------------------------------------------------------------------

    def get_project_defaults(self) -> Dict[str, str]:
        st = self.load_state()
        return dict(st.get("project_defaults") or {})

    def set_project_default(self, project_id: str, preferred_rhythm: str) -> Dict[str, str]:
        pid = str(project_id or "global").strip() or "global"
        avail = {r["id"] for r in list_available_rhythms()} | {"auto"}
        if preferred_rhythm not in avail:
            raise ValueError(f"未知的节律 ID: {preferred_rhythm}")
        st = self.load_state()
        defaults = dict(st.get("project_defaults") or {})
        defaults[pid] = preferred_rhythm
        st["project_defaults"] = defaults
        self.save_state(st)
        return defaults

    def update_project_defaults(self, mapping: Dict[str, str]) -> Dict[str, str]:
        avail = {r["id"] for r in list_available_rhythms()} | {"auto"}
        st = self.load_state()
        defaults = dict(st.get("project_defaults") or {})
        for pid, rid in (mapping or {}).items():
            clean_pid = str(pid or "").strip()
            clean_rid = str(rid or "").strip()
            if clean_pid and clean_rid in avail:
                defaults[clean_pid] = clean_rid
        st["project_defaults"] = defaults
        self.save_state(st)
        return defaults

    # ------------------------------------------------------------------
    # Hook 1: Two-Stage Auto-Classification & Single-Turn Cross-Rhythm Triage
    # ------------------------------------------------------------------

    def _score_prompt_against_rhythms(
        self,
        prompt: str,
        available_rhythms: List[Dict[str, Any]],
        override_lexicon: Dict[str, Dict[str, float]],
    ) -> Tuple[Optional[str], float, str, float]:
        """Return `(best_rhythm_id, best_score, reason, runner_up_score)`."""
        low = str(prompt or "").strip().lower()
        tokens = _extract_tokens(low)
        avail_map = {str(r["id"]): r for r in available_rhythms if isinstance(r, dict) and r.get("id")}
        scores: Dict[str, float] = {rid: 0.0 for rid in avail_map}
        reasons: Dict[str, str] = {}

        # 1) Built-in intent feature lexicon
        for rid, spec in INTENT_LEXICON.items():
            if rid not in scores:
                continue
            hits = [cue for cue in spec["cues"] if cue in low]
            if hits:
                # Quick QA cues have slightly lower weight than domain-specific clinical/engineering/explore cues
                base_w = 0.75 if rid == "quick_qa" else 1.25
                scores[rid] += base_w + 0.55 * min(3, len(hits) - 1)
                reasons[rid] = spec["reason"]

        # 2) Custom rhythms match by label / description / learned override lexicon
        for rid, meta in avail_map.items():
            if not meta.get("is_builtin", True):
                lbl = str(meta.get("label") or "").lower()
                if lbl and lbl in low:
                    scores[rid] += 1.6
                    reasons[rid] = f"命中自定义节律「{meta.get('label')}」特征"
            lex = override_lexicon.get(rid) or {}
            if isinstance(lex, dict) and tokens:
                lex_boost = sum(float(lex.get(tok, 0.0)) for tok in tokens)
                if lex_boost > 0:
                    scores[rid] += lex_boost
                    lbl_name = str(meta.get("label") or POOL_LABELS.get(rid, rid))
                    reasons.setdefault(rid, f"依据你的历史纠偏偏好匹配「{lbl_name}」")

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked or ranked[0][1] <= 0.0:
            return None, 0.0, "", 0.0
        best_id, best_sc = ranked[0]
        second_sc = ranked[1][1] if len(ranked) > 1 else 0.0
        return best_id, best_sc, reasons.get(best_id, f"匹配「{avail_map[best_id].get('label', best_id)}」"), second_sc

    def on_before_rhythm_select(
        self,
        *,
        project_id: str,
        user_prompt: str,
        default_rhythm: str,
        available_rhythms: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Two-stage triage with first-class `auto` (✨ 自动档) mode:
        - If project is bound to `auto` (or unbound): dynamically pick the best rhythm pool
          for the current prompt on every turn (falling back to `default_rhythm`).
        - If project is explicitly pinned to a fixed rhythm: prefer that rhythm and switch
          temporarily only when prompt strongly crosses intent.
        """
        st = self.load_state()
        if not st.get("enabled", True):
            return None

        avail_ids = {str(r["id"]) for r in available_rhythms if isinstance(r, dict) and r.get("id")}
        if not avail_ids:
            return None

        pid = str(project_id or "global").strip() or "global"
        proj_defaults = st.get("project_defaults") or {}
        raw_proj_rhythm = proj_defaults.get(pid, "auto")
        is_auto_mode = (not raw_proj_rhythm) or str(raw_proj_rhythm).strip().lower() == "auto"

        override_lex = st.get("override_lexicon") or {}
        best_id, best_sc, best_reason, second_sc = self._score_prompt_against_rhythms(
            user_prompt,
            available_rhythms,
            override_lex,
        )

        # Compute transparent routing confidence in [0.0, 1.0]
        if best_id is None or best_sc <= 0.0:
            fallback_rid = default_rhythm if default_rhythm in avail_ids else next(iter(avail_ids))
            chosen = fallback_rid if is_auto_mode else (raw_proj_rhythm if raw_proj_rhythm in avail_ids else fallback_rid)
            return {
                "selected_rhythm": chosen,
                "confidence": 0.48 if is_auto_mode else 0.42,
                "reason": "自动档随任务定调（沿用基准节律）" if is_auto_mode else "沿用项目默认节律（当前任务特征较新）",
                "is_cross_rhythm": False,
                "auto_mode": is_auto_mode,
            }

        margin = max(0.0, best_sc - second_sc)
        raw_conf = min(0.96, 0.46 + 0.18 * best_sc + 0.12 * margin)
        if second_sc >= best_sc * 0.75 and second_sc > 0:
            raw_conf = min(raw_conf, 0.54)
        confidence = round(max(0.25, min(0.98, raw_conf)), 3)

        if is_auto_mode:
            # In Auto mode, directly select the top-scoring pool for this turn's task!
            chosen_auto = best_id if best_id in avail_ids else (default_rhythm if default_rhythm in avail_ids else next(iter(avail_ids)))
            return {
                "selected_rhythm": chosen_auto,
                "confidence": confidence,
                "reason": f"✨ 自动档定调：{best_reason or '按当前任务特征匹配'}",
                "is_cross_rhythm": chosen_auto != default_rhythm,
                "auto_mode": True,
            }

        proj_rhythm = raw_proj_rhythm if raw_proj_rhythm in avail_ids else (default_rhythm if default_rhythm in avail_ids else next(iter(avail_ids)))
        # Stage 2: Cross-rhythm temporary switch (ONLY when prompt clearly crosses mode vs project default)
        if best_id != proj_rhythm and best_sc >= 1.20 and confidence >= 0.65:
            return {
                "selected_rhythm": best_id,
                "confidence": confidence,
                "reason": best_reason or "检测到跨模式任务意图",
                "is_cross_rhythm": True,
                "auto_mode": False,
            }

        return {
            "selected_rhythm": proj_rhythm,
            "confidence": confidence if best_id == proj_rhythm else round(min(confidence, 0.55), 3),
            "reason": best_reason if best_id == proj_rhythm else "沿用项目默认节律",
            "is_cross_rhythm": False,
            "auto_mode": False,
        }

    # ------------------------------------------------------------------
    # User Manual Micro-Capsule Override Feedback
    # ------------------------------------------------------------------

    def record_override(
        self,
        *,
        turn_id: str = "",
        project_id: str = "global",
        prompt: str = "",
        from_rhythm: str = "",
        to_rhythm: str = "",
    ) -> Dict[str, Any]:
        """Record a human override from the micro-capsule as high-weight lexicon feedback."""
        avail = {r["id"] for r in list_available_rhythms()}
        if to_rhythm not in avail:
            raise ValueError(f"未知目标节律: {to_rhythm}")

        st = self.load_state()
        tokens = _extract_tokens(prompt)
        lex: Dict[str, Dict[str, float]] = dict(st.get("override_lexicon") or {})
        target_map = dict(lex.get(to_rhythm) or {})
        for tok in tokens[:8]:
            target_map[tok] = round(min(3.0, float(target_map.get(tok, 0.0)) + 0.90), 3)
        lex[to_rhythm] = target_map

        if from_rhythm and from_rhythm != to_rhythm and from_rhythm in lex:
            src_map = dict(lex.get(from_rhythm) or {})
            for tok in tokens[:8]:
                if tok in src_map:
                    src_map[tok] = round(max(0.0, float(src_map[tok]) - 0.35), 3)
            lex[from_rhythm] = {k: v for k, v in src_map.items() if v > 0.05}

        entry = {
            "id": f"ovr-{uuid.uuid4().hex[:8]}",
            "turn_id": str(turn_id or ""),
            "project_id": str(project_id or "global"),
            "prompt_excerpt": str(prompt or "").strip()[:160],
            "from_rhythm": str(from_rhythm or ""),
            "to_rhythm": str(to_rhythm),
            "tokens_learned": tokens[:8],
            "timestamp": time.time(),
        }
        hist = list(st.get("override_history") or [])
        hist.append(entry)
        st["override_lexicon"] = lex
        st["override_history"] = hist
        self.save_state(st)
        return entry

    # ------------------------------------------------------------------
    # Hook 2: Pure-Python 0-Token Sentinel Monitor (Signals A & B)
    # ------------------------------------------------------------------

    def _has_pending_for_trigger(self, proposals: List[Dict[str, Any]], trigger_key: str) -> bool:
        return any(
            p.get("status") == "pending" and p.get("trigger_key") == trigger_key
            for p in proposals
        )

    def _in_cooldown(self, st: Dict[str, Any], trigger_key: str) -> bool:
        cooldowns = st.get("cooldowns") or {}
        until_turn = int(cooldowns.get(trigger_key, 0) or 0)
        return int(st.get("turn_counter", 0)) < until_turn

    def _build_oscillation_proposal(
        self,
        *,
        rhythm_id: str,
        flips: int,
        avg_pain: float,
        recent_tags: List[str],
        available_rhythms: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        avail_map = {r["id"]: r for r in available_rhythms}
        parent_label = str((avail_map.get(rhythm_id) or {}).get("label") or POOL_LABELS.get(rhythm_id, rhythm_id))
        existing_ids = set(avail_map.keys())
        tag_hint = recent_tags[0] if recent_tags else ""

        if rhythm_id == "engineering_build":
            display_name = "交互美学节律" if any(t in ("code_canvas", "frontend", "ui", "html") for t in recent_tags) else "工程精调节律"
            proposed_id = _slugify_rhythm_id("ui_craft_rhythm" if "美学" in display_name else "engineering_refine", existing_ids)
            insight = f"最近几轮在「{parent_label}」里，两类不同偏好的任务反复拉扯节奏，听起来像两首脾气不同的曲子。"
        elif rhythm_id == "clinical_rigor":
            display_name = "循证精审节律"
            proposed_id = _slugify_rhythm_id("clinical_deep_audit", existing_ids)
            insight = f"最近在「{parent_label}」中，快速检索与深度循证审稿反复来回拉锯，或许值得拆出一段更从容的新节律。"
        elif rhythm_id == "open_explore":
            display_name = "结构构思节律"
            proposed_id = _slugify_rhythm_id("structured_ideation", existing_ids)
            insight = f"最近「{parent_label}」里自由发散与收敛定稿在互相牵扯，给其中一类独立谱成新节律会更顺手。"
        else:
            display_name = f"{parent_label[:2]}变奏节律"
            proposed_id = _slugify_rhythm_id(f"{rhythm_id}_variant", existing_ids)
            insight = f"最近在「{parent_label}」里连续出现方向拉锯，听起来已经长出了另一段独立脾气的新节律。"

        color_hex = _pick_next_morandi_color(available_rhythms)
        return {
            "proposal_id": f"rprop-{uuid.uuid4().hex[:8]}",
            "proposed_rhythm_id": proposed_id,
            "display_name": display_name,
            "color_hex": color_hex,
            "insight_text": insight,
            "description": f"由「{parent_label}」裂变而来 · 承接拉锯子场景（{tag_hint or '多模态细分'}）",
            "parent_rhythm_id": rhythm_id,
            "trigger_type": "parameter_oscillation",
            "trigger_key": f"oscillation:{rhythm_id}",
            "evidence_summary": f"近 {OSCILLATION_WINDOW} 轮内出现 {flips} 次反向调参拉扯，近期平均痛觉 {avg_pain:.2f}",
            "status": "pending",
            "created_at": time.time(),
        }

    def _build_low_confidence_proposal(
        self,
        *,
        parent_rhythm_id: str,
        hits: int,
        recent_tags: List[str],
        available_rhythms: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        avail_map = {r["id"]: r for r in available_rhythms}
        parent_label = str((avail_map.get(parent_rhythm_id) or {}).get("label") or POOL_LABELS.get(parent_rhythm_id, parent_rhythm_id))
        existing_ids = set(avail_map.keys())

        tag_label = ""
        for t in recent_tags:
            if t and t not in ("general", "quick_qa"):
                tag_label = t
                break
        if tag_label:
            display_name = f"{tag_label[:4]}专属节律"
            proposed_id = _slugify_rhythm_id(f"rhythm_{tag_label}", existing_ids)
        else:
            display_name = "新锐专属节律"
            proposed_id = _slugify_rhythm_id("emerging_rhythm", existing_ids)

        color_hex = _pick_next_morandi_color(available_rhythms)
        insight = f"最近连续遇到 {hits} 次现有节律都贴合得不太顺手的新任务，像是悄悄冒出了一段新曲风。"
        return {
            "proposal_id": f"rprop-{uuid.uuid4().hex[:8]}",
            "proposed_rhythm_id": proposed_id,
            "display_name": display_name,
            "color_hex": color_hex,
            "insight_text": insight,
            "description": f"为高频边缘新任务独立起谱 · 初始承袭「{parent_label}」基线",
            "parent_rhythm_id": parent_rhythm_id,
            "trigger_type": "low_confidence_cluster",
            "trigger_key": f"low_conf:{parent_rhythm_id}",
            "evidence_summary": f"近 {LOW_CONF_WINDOW} 轮累计 {hits} 次低置信分诊（< {LOW_CONF_THRESHOLD:.1f}）并伴随痛觉反馈",
            "status": "pending",
            "created_at": time.time(),
        }

    def on_after_turn_feedback(self, turn_record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Read-only 0-token post-turn sentinel. NEVER mutates `synaptic_weights.json`."""
        st = self.load_state()
        if not st.get("enabled", True):
            return None

        st["turn_counter"] = int(st.get("turn_counter", 0)) + 1
        rec = {
            "turn_num": st["turn_counter"],
            "turn_id": str(turn_record.get("turn_id") or f"turn-{st['turn_counter']}"),
            "rhythm_id": str(turn_record.get("rhythm_id") or "engineering_build"),
            "project_id": str(turn_record.get("project_id") or "global"),
            "routing_confidence": round(float(turn_record.get("routing_confidence", 0.8)), 4),
            "pain_score": round(max(0.0, min(1.0, float(turn_record.get("pain_score", 0.0)))), 4),
            "delta_beta": round(float(turn_record.get("delta_beta", 0.0)), 4),
            "delta_lambda": round(float(turn_record.get("delta_lambda", 0.0)), 4),
            "task_tags": list(turn_record.get("task_tags") or [])[:6],
            "ts": time.time(),
        }
        telemetry = list(st.get("turn_telemetry") or [])
        telemetry.append(rec)
        st["turn_telemetry"] = telemetry

        available = list_available_rhythms()
        proposals = list(st.get("proposals") or [])

        # Hard Redline 1: Total rhythms <= 8 -> stop generating new proposals, surface calm capacity hint
        if len(available) >= MAX_TOTAL_RHYTHMS:
            st["capacity_notice"] = (
                f"当前已拥有 {len(available)} 套节律（已达上限 {MAX_TOTAL_RHYTHMS} 套），"
                "建议先合并或归档长期未使用的冷门节律，再谱入新节律。"
            )
            self.save_state(st)
            return None
        st["capacity_notice"] = None

        created_proposal: Optional[Dict[str, Any]] = None
        rid = rec["rhythm_id"]

        # --- Signal A: Parameter Oscillation (Tug-of-War) ---
        rhythm_recent = [t for t in telemetry if t.get("rhythm_id") == rid][-OSCILLATION_WINDOW:]
        beta_flips = _count_sign_flips([float(t.get("delta_beta", 0.0)) for t in rhythm_recent])
        lam_flips = _count_sign_flips([float(t.get("delta_lambda", 0.0)) for t in rhythm_recent])
        max_flips = max(beta_flips, lam_flips)
        avg_pain = (
            sum(float(t.get("pain_score", 0.0)) for t in rhythm_recent) / max(1, len(rhythm_recent))
            if rhythm_recent
            else 0.0
        )
        osc_key = f"oscillation:{rid}"
        if (
            max_flips >= OSCILLATION_MIN_FLIPS
            and avg_pain >= OSCILLATION_MIN_AVG_PAIN
            and not self._has_pending_for_trigger(proposals, osc_key)
            and not self._in_cooldown(st, osc_key)
        ):
            recent_tags = [tag for t in reversed(rhythm_recent) for tag in (t.get("task_tags") or [])]
            created_proposal = self._build_oscillation_proposal(
                rhythm_id=rid,
                flips=max_flips,
                avg_pain=avg_pain,
                recent_tags=recent_tags,
                available_rhythms=available,
            )
            proposals.append(created_proposal)

        # --- Signal B: Edge-Task Cluster (Low-Confidence Triage + Pain) ---
        if created_proposal is None:
            recent_all = telemetry[-LOW_CONF_WINDOW:]
            low_conf_pain_hits = [
                t
                for t in recent_all
                if float(t.get("routing_confidence", 1.0)) < LOW_CONF_THRESHOLD
                and float(t.get("pain_score", 0.0)) > 0.0
            ]
            lc_key = f"low_conf:{rid}"
            if (
                len(low_conf_pain_hits) >= LOW_CONF_MIN_HITS
                and not self._has_pending_for_trigger(proposals, lc_key)
                and not self._in_cooldown(st, lc_key)
            ):
                recent_tags = [tag for t in reversed(low_conf_pain_hits) for tag in (t.get("task_tags") or [])]
                created_proposal = self._build_low_confidence_proposal(
                    parent_rhythm_id=rid,
                    hits=len(low_conf_pain_hits),
                    recent_tags=recent_tags,
                    available_rhythms=available,
                )
                proposals.append(created_proposal)

        st["proposals"] = proposals[-40:]
        self.save_state(st)
        return created_proposal

    # ------------------------------------------------------------------
    # Proposal Queries & Human Approval / Dismissal Gates
    # ------------------------------------------------------------------

    def list_proposals(self, *, status: Optional[str] = "pending") -> List[Dict[str, Any]]:
        st = self.load_state()
        items = list(st.get("proposals") or [])
        if status:
            items = [p for p in items if p.get("status") == status]
        return list(reversed(items))

    def approve_proposal(
        self,
        proposal_id: str,
        *,
        display_name: Optional[str] = None,
        color_hex: Optional[str] = None,
        bind_to_project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explicit Human Approval Gate: writes new rhythm to `synaptic_weights.json` by deep-copying parent."""
        st = self.load_state()
        proposals = list(st.get("proposals") or [])
        target = None
        for p in proposals:
            if p.get("proposal_id") == proposal_id:
                target = p
                break
        if target is None:
            raise KeyError(f"未找到节律提案: {proposal_id}")
        if target.get("status") != "pending":
            raise ValueError(f"该提案当前状态为 {target.get('status')}，无法重复审批")

        final_name = str(display_name or target.get("display_name") or target.get("proposed_rhythm_id")).strip()
        final_color = str(color_hex or target.get("color_hex") or "#7B6B8D").strip()
        parent_id = str(target.get("parent_rhythm_id") or "engineering_build")
        existing_ids = {r["id"] for r in list_available_rhythms()}
        rhythm_id = _slugify_rhythm_id(str(target.get("proposed_rhythm_id") or "custom_rhythm"), existing_ids)

        created = add_custom_rhythm_pool(
            rhythm_id=rhythm_id,
            display_name=final_name,
            parent_rhythm_id=parent_id,
            color_hex=final_color,
            description=str(target.get("description") or ""),
        )

        target["status"] = "approved"
        target["display_name"] = final_name
        target["color_hex"] = final_color
        target["approved_rhythm_id"] = created["rhythm_id"]
        target["approved_at"] = time.time()

        if bind_to_project_id:
            defaults = dict(st.get("project_defaults") or {})
            defaults[str(bind_to_project_id).strip()] = created["rhythm_id"]
            st["project_defaults"] = defaults

        st["proposals"] = proposals
        self.save_state(st)
        return {
            "approved": True,
            "proposal": copy.deepcopy(target),
            "rhythm_id": created["rhythm_id"],
            "rhythm": created["rhythm"],
            "total_rhythms": created["total_rhythms"],
            "project_defaults": dict(st.get("project_defaults") or {}),
        }

    def dismiss_proposal(self, proposal_id: str) -> Dict[str, Any]:
        """Dismiss proposal and enforce a 30-turn silent cooldown for its trigger source."""
        st = self.load_state()
        proposals = list(st.get("proposals") or [])
        target = None
        for p in proposals:
            if p.get("proposal_id") == proposal_id:
                target = p
                break
        if target is None:
            raise KeyError(f"未找到节律提案: {proposal_id}")

        target["status"] = "dismissed"
        target["dismissed_at"] = time.time()
        trigger_key = str(target.get("trigger_key") or f"{target.get('trigger_type')}:{target.get('parent_rhythm_id')}")
        cooldown_until = int(st.get("turn_counter", 0)) + COOLDOWN_TURNS
        cooldowns = dict(st.get("cooldowns") or {})
        cooldowns[trigger_key] = cooldown_until
        st["cooldowns"] = cooldowns
        st["proposals"] = proposals
        self.save_state(st)
        return {
            "dismissed": True,
            "proposal_id": proposal_id,
            "trigger_key": trigger_key,
            "cooldown_turns": COOLDOWN_TURNS,
            "cooldown_until_turn": cooldown_until,
        }

    def get_status_summary(self) -> Dict[str, Any]:
        st = self.load_state()
        available = list_available_rhythms()
        pending = [p for p in (st.get("proposals") or []) if p.get("status") == "pending"]
        return {
            "plugin_id": "rhythm_architect",
            "name": "节律调谐器 · Rhythm Architect",
            "enabled": bool(st.get("enabled", True)),
            "turn_counter": int(st.get("turn_counter", 0)),
            "total_rhythms": len(available),
            "max_rhythms": MAX_TOTAL_RHYTHMS,
            "available_rhythms": available,
            "project_defaults": dict(st.get("project_defaults") or {}),
            "pending_proposals": list(reversed(pending)),
            "pending_count": len(pending),
            "capacity_notice": st.get("capacity_notice"),
            "override_count": len(st.get("override_history") or []),
            "cooldowns": dict(st.get("cooldowns") or {}),
        }
