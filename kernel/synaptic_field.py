"""Synaptic Concentration Dish, Two-Layer Concentration Cards & AST-Whitelisted Formula Engine.

Architecture:
1. Two-Layer Concentration Cards (Track-Partitioned):
   - Card Epitope (transmitted to swarm & thalamus): lightweight structured fields:
       `id`, `type` (`hypothesis | evidence | veto | help`), `track` (default `"main"`),
       `depends_on` (optional list of upstream track IDs, default `[]`),
       `payload` (high-SNR minimal complete evidence unit — NO pleasantries or essay dumps,
                  NO rigid 80-char truncation that cuts key premises/numbers/contraindications),
       `concentration` (`0.0 ~ 1.0`), `self_fit` (`{capable: bool, gap: str}`), `artifact_id`.
   - Specimen Drawer (`artifact_store`): full long-form text, code, and HTML sandboxes reside
     solely in the background dictionary and are NEVER broadcast inside cards; fetched only on
     final `deliver(artifact_id)` or explicit verifier inspection.
2. Synaptic Dynamics Engine:
   - Default formula: `C_{t+1} = clamp(c * lam + alpha * confirm - beta * veto, 0.0, 1.0)`
     (defaults: `lam=0.8`, `alpha_cross_vendor=0.38`, `alpha_same_model=0.24`, `beta=0.6`,
     persisted in `data/synaptic_weights.json`).
   - Single-Bee Confidence Cap: a single bee (`bee_id`) can push concentration to AT MOST `0.5`.
     Crossing the `0.8` firing threshold requires either:
       (a) cross-vendor heterogeneous model confirmation (`alpha_cross_vendor`),
       (b) same-model adversarial/verification clone confirmation (distinct `bee_id` with
           `stance in ("verify", "falsify")`, using `alpha_same_model < alpha_cross_vendor`), or
       (c) objective verification pass.
   - Track-Scoped Lateral Inhibition: when a card breaks through, ONLY competing `hypothesis`
     cards in the SAME `track` have their concentration halved (`* 0.5`). Complementary cards
     in OTHER tracks are strictly untouched.
   - Natural Evaporation: unreinforced cards decay by `lam` at the end of each evolution round.
3. Whitelisted AST Formula Evaluator:
   - Strictly forbids `eval()`, `exec()`, attribute access, imports, lambdas, comprehensions,
     or arbitrary function calls. Only safe math/comparison/min/max/clamp expressions are allowed.
"""

from __future__ import annotations

import ast
import operator
import re
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

CardType = Literal["hypothesis", "evidence", "veto", "help"]
VALID_CARD_TYPES = frozenset({"hypothesis", "evidence", "veto", "help"})
VALID_STANCES = frozenset({"explore", "falsify", "verify", "synthesize"})

EPITOPE_FIELDS = (
    "id",
    "type",
    "track",
    "depends_on",
    "payload",
    "concentration",
    "self_fit",
    "artifact_id",
)
# Effect-first guard: NO rigid 80-char cutoff; allow complete minimal evidence units
# while preventing accidental multi-page raw essay pastes inside card epitopes.
PAYLOAD_SAFETY_CEILING = 480

SINGLE_BEE_CONCENTRATION_CAP = 0.50
FIRING_THRESHOLD = 0.80
LATERAL_INHIBITION_TRIGGER = 0.70
LATERAL_INHIBITION_FACTOR = 0.50

DEFAULT_FORMULA_EXPR = "clamp(c * lam + alpha * confirm - beta * veto, 0.0, 1.0)"
DEFAULT_ALPHA_CROSS_VENDOR = 0.38
DEFAULT_ALPHA_SAME_MODEL = 0.24

_PLEASANTRY_PREFIX_RE = re.compile(
    r"^(?:好的[，,。！!]?|当然[，,。！!]?|没问题[，,。！!]?|以下是|下面为您|很高兴为您|作为一个?AI)\s*",
    re.IGNORECASE,
)


class UnsafeFormulaError(ValueError):
    """Raised when a candidate synaptic dynamics formula violates the AST allowlist."""


_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-9 else a,
    ast.Pow: lambda a, b: float(a) ** max(-4.0, min(4.0, float(b))),
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: lambda x: not bool(x),
}
_ALLOWED_CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_ALLOWED_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "clamp": lambda v, lo=0.0, hi=1.0: max(float(lo), min(float(hi), float(v))),
}
_ALLOWED_VARS = frozenset(
    {"c", "lam", "alpha", "beta", "confirm", "veto", "trust", "cost_penalty"}
)


def _eval_ast_node(node: ast.AST, env: Dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise UnsafeFormulaError(f"不允许的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id not in _ALLOWED_VARS:
            raise UnsafeFormulaError(f"白名单外变量名: {node.id}")
        return float(env.get(node.id, 0.0))
    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeFormulaError(f"不允许的二元运算符: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.left, env), _eval_ast_node(node.right, env)))
    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeFormulaError(f"不允许的一元运算符: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand, env))
    if isinstance(node, ast.BoolOp):
        vals = [_eval_ast_node(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(bool(v) for v in vals)
        if isinstance(node.op, ast.Or):
            return any(bool(v) for v in vals)
        raise UnsafeFormulaError(f"不允许的布尔运算符: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_ast_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            cmp_fn = _ALLOWED_CMP_OPS.get(type(op))
            if cmp_fn is None:
                raise UnsafeFormulaError(f"不允许的比较符: {type(op).__name__}")
            right = _eval_ast_node(comp, env)
            if not cmp_fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_ast_node(node.test, env)
        return _eval_ast_node(node.body if cond else node.orelse, env)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            func_desc = ast.dump(node.func)
            raise UnsafeFormulaError(f"白名单外函数调用被拦截: {func_desc}")
        if node.keywords:
            raise UnsafeFormulaError("白名单公式禁止关键字参数")
        args = [_eval_ast_node(a, env) for a in node.args]
        return float(_ALLOWED_FUNCS[node.func.id](*args))
    raise UnsafeFormulaError(f"不允许的语法节点: {type(node).__name__}")


def validate_formula_expression(expr: str) -> ast.Expression:
    """Parse and strictly validate a candidate formula expression against the AST allowlist."""
    cleaned = str(expr or "").strip()
    if not cleaned or len(cleaned) > 240:
        raise UnsafeFormulaError("公式为空或超出 240 字符安全长度限制")
    if "__" in cleaned:
        raise UnsafeFormulaError("禁止双下划线标识符")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeFormulaError(f"公式语法错误: {exc}") from exc

    probe_env = {
        "c": 0.45,
        "lam": 0.8,
        "alpha": 0.35,
        "beta": 0.6,
        "confirm": 1.0,
        "veto": 0.0,
        "trust": 0.85,
        "cost_penalty": 0.05,
    }
    val = _eval_ast_node(tree, probe_env)
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise UnsafeFormulaError("公式返回值必须为数值类型")
    return tree


def safe_eval_synaptic_formula(
    expr: str,
    *,
    c: float,
    lam: float = 0.8,
    alpha: float = 0.35,
    beta: float = 0.6,
    confirm: float = 0.0,
    veto: float = 0.0,
    trust: float = 0.85,
    cost_penalty: float = 0.0,
) -> float:
    """Safely evaluate a whitelisted synaptic dynamics formula and clamp result to [0.0, 1.0]."""
    tree = validate_formula_expression(expr)
    env = {
        "c": float(c),
        "lam": float(lam),
        "alpha": float(alpha),
        "beta": float(beta),
        "confirm": float(confirm),
        "veto": float(veto),
        "trust": float(trust),
        "cost_penalty": float(cost_penalty),
    }
    raw = float(_eval_ast_node(tree, env))
    return round(max(0.0, min(1.0, raw)), 4)


def clean_evidence_payload(text: str, safety_ceiling: int = PAYLOAD_SAFETY_CEILING) -> str:
    """Preserve a high-SNR minimal complete evidence unit without hard 80-char truncation.

    - Strips pleasantry openers & collapses noisy whitespace/code-fence boilerplate.
    - Preserves key premises, quantitative figures, contraindications, and logical rationale
      completely (only capping extreme raw-essay accidental dumps above `safety_ceiling`).
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    # Strip fenced code dumps if someone accidentally stuffed full HTML into payload
    raw = re.sub(r"```[\s\S]*?```", "[见标本抽屉代码]", raw)
    compact = " ".join(raw.split())
    compact = _PLEASANTRY_PREFIX_RE.sub("", compact).strip()
    if len(compact) <= safety_ceiling:
        return compact
    # Trim cleanly at nearest sentence boundary before safety ceiling when possible
    cut = compact[:safety_ceiling]
    for sep in ("。", "；", ". ", "; "):
        idx = cut.rfind(sep)
        if idx >= int(safety_ceiling * 0.55):
            return cut[: idx + 1].strip()
    return cut.rstrip() + "…"


# Alias retained for backwards compatibility
truncate_payload = clean_evidence_payload


class SynapticConcentrationDish:
    """Two-layer Track-Partitioned Synaptic Concentration Dish (Epitopes + Artifact Drawer).

    - Cards carry `id`, `type`, `track`, `depends_on`, `payload`, `concentration`, `self_fit`, `artifact_id`.
    - Full long texts / code / HTML live inside `artifact_store` and are retrieved by `artifact_id`.
    - Supports unlimited tracks (bounded only by task decoupling need & brainstem budget/step fuses).
    - Enforces:
      * Single-bee cap (`<= 0.5`) until independent confirmation (cross-vendor with `alpha_cross_vendor`,
        or same-model adversarial/verify clone with `alpha_same_model < alpha_cross_vendor`, or objective pass).
      * Track-scoped lateral inhibition (only weakens competing cards in the SAME `track`!).
      * Dependency-aware track scheduling (`depends_on` injects upstream qualified evidence cards).
      * Natural per-round lambda evaporation.
    """

    def __init__(
        self,
        *,
        lam: float = 0.8,
        alpha: float = 0.35,
        alpha_cross_vendor: Optional[float] = None,
        alpha_same_model: Optional[float] = None,
        beta: float = 0.6,
        formula_expr: str = DEFAULT_FORMULA_EXPR,
        firing_threshold: float = FIRING_THRESHOLD,
    ) -> None:
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.alpha_cross_vendor = float(
            alpha_cross_vendor if alpha_cross_vendor is not None else max(self.alpha, DEFAULT_ALPHA_CROSS_VENDOR)
        )
        self.alpha_same_model = float(
            alpha_same_model
            if alpha_same_model is not None
            else min(self.alpha_cross_vendor - 0.05, DEFAULT_ALPHA_SAME_MODEL)
        )
        self.beta = float(beta)
        self.formula_expr = formula_expr or DEFAULT_FORMULA_EXPR
        self.firing_threshold = float(firing_threshold)

        # Public card epitopes keyed by card_id
        self.cards: Dict[str, Dict[str, Any]] = {}
        # Private background specimen drawer (`artifact_id -> full content + metadata`)
        self.artifact_store: Dict[str, Dict[str, Any]] = {}
        # Track registry: track_id -> {track, goal, depends_on, required}
        self.tracks: Dict[str, Dict[str, Any]] = {
            "main": {"track": "main", "goal": "主交付赛道", "depends_on": [], "required": True}
        }
        # Provenance tracking (kept out of card epitope!) to enforce single-bee cap & same/cross weighting
        self._contributors: Dict[str, Set[str]] = {}
        self._source_models: Dict[str, Set[str]] = {}
        self._objective_verified: Dict[str, bool] = {}
        self._reinforced_this_round: Set[str] = set()
        # Anti-seizure locks: broken DAG cycle edges log & per-track falsification refractory blacklist
        self.broken_cycle_edges: List[Dict[str, str]] = []
        self.refractory_blacklist: Dict[str, List[str]] = {}
        # Concise ECG trace for collapsible frontend Synaptic ECG panel (never mixed into answer body!)
        self.ecg_trace: List[Dict[str, Any]] = []
        self._card_seq = 0
        self._artifact_seq = 0

    def break_track_dependency_cycles(self) -> List[Dict[str, str]]:
        """Anti-Seizure Lock 1: Validate `depends_on` as a strict DAG and break any dependency cycle.

        If a cycle (e.g., A <-> B or A -> B -> C -> A) is detected, automatically disconnects the
        latest-declared dependency edge in the cycle and logs it in `self.broken_cycle_edges` & ECG.
        """
        decl_order = {tid: idx for idx, tid in enumerate(self.tracks.keys())}
        broken_now: List[Dict[str, str]] = []

        while True:
            color: Dict[str, int] = {tid: 0 for tid in self.tracks}  # 0=unvisited, 1=visiting, 2=done
            parent_stack: List[str] = []
            cycle_nodes: Optional[List[str]] = None

            def _dfs(u: str) -> bool:
                nonlocal cycle_nodes
                color[u] = 1
                parent_stack.append(u)
                for dep in list(self.tracks[u].get("depends_on") or []):
                    if dep not in self.tracks:
                        continue
                    if color[dep] == 1:
                        start_i = parent_stack.index(dep)
                        cycle_nodes = parent_stack[start_i:] + [dep]
                        return True
                    if color[dep] == 0 and _dfs(dep):
                        return True
                parent_stack.pop()
                color[u] = 2
                return False

            for tid in list(self.tracks.keys()):
                if color[tid] == 0 and _dfs(tid):
                    break

            if not cycle_nodes or len(cycle_nodes) < 2:
                break

            # Edges in cycle are (u -> dep) where track `u` declared `dep` in `depends_on`.
            # Break the edge belonging to the latest-declared track in the cycle.
            cycle_edges: List[Tuple[str, str]] = [
                (cycle_nodes[i], cycle_nodes[i + 1]) for i in range(len(cycle_nodes) - 1)
            ]
            victim_u, victim_dep = max(
                cycle_edges,
                key=lambda e: (decl_order.get(e[0], 0), decl_order.get(e[1], 0)),
            )
            deps_list = list(self.tracks[victim_u].get("depends_on") or [])
            if victim_dep in deps_list:
                deps_list.remove(victim_dep)
                self.tracks[victim_u]["depends_on"] = deps_list
            rec = {
                "track": victim_u,
                "removed_depends_on": victim_dep,
                "cycle": " -> ".join(cycle_nodes),
            }
            broken_now.append(rec)
            self.broken_cycle_edges.append(rec)
            self._record_ecg(
                kind="dag_break",
                card_id=victim_u,
                track=victim_u,
                text=f"[防癫痫DAG拆弹] 检测到环路({rec['cycle']})，已断开最晚边 {victim_u}→{victim_dep}",
                concentration=0.0,
            )

        return broken_now

    def record_refractory_item(self, track: str, summary: str) -> None:
        """Anti-Seizure Lock 2: Add a falsified/vetoed claim to this track's refractory blacklist."""
        trk = str(track or "main").strip() or "main"
        clean = clean_evidence_payload(summary, safety_ceiling=200)
        if not clean:
            return
        items = self.refractory_blacklist.setdefault(trk, [])
        if clean not in items:
            items.append(clean)
            trk_tag = f"@{trk}" if trk != "main" else ""
            self._record_ecg(
                kind="refractory",
                card_id="blacklist",
                track=trk,
                text=f"[证伪不应期{trk_tag}] 写入黑名单防重复踩坑：{clean[:52]}",
                concentration=0.0,
            )

    def get_refractory_blacklist(self, track: str = "main") -> List[str]:
        """Return all falsified/vetoed claim summaries for `track` in this turn."""
        return list(self.refractory_blacklist.get(str(track or "main").strip() or "main") or [])

    def register_tracks(self, track_specs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Register one or more task tracks (NO artificial <=3 cap) and enforce cycle-free DAG."""
        valid = [t for t in (track_specs or []) if isinstance(t, dict) and str(t.get("track") or "").strip()]
        if not valid:
            return dict(self.tracks)
        new_map: Dict[str, Dict[str, Any]] = {}
        for item in valid:
            tid = str(item.get("track")).strip()
            deps_raw = item.get("depends_on") if isinstance(item.get("depends_on"), list) else []
            deps = [str(d).strip() for d in deps_raw if str(d).strip() and str(d).strip() != tid]
            new_map[tid] = {
                "track": tid,
                "goal": str(item.get("goal") or tid).strip(),
                "depends_on": list(dict.fromkeys(deps)),
                "required": bool(item.get("required", True)),
            }
        self.tracks = new_map
        self.break_track_dependency_cycles()
        return dict(self.tracks)

    def store_artifact(
        self,
        content: str,
        *,
        node_id: str = "",
        bee_id: str = "",
        track: str = "main",
        role_slice: str = "",
        stance: str = "explore",
        latency_ms: int = 0,
        cost_cny: float = 0.0,
        tokens_est: int = 0,
        artifact_id: Optional[str] = None,
    ) -> str:
        """Deposit full draft / code / HTML into the background specimen drawer."""
        if not artifact_id:
            self._artifact_seq += 1
            artifact_id = f"art-{self._artifact_seq}-{uuid.uuid4().hex[:6]}"
        self.artifact_store[artifact_id] = {
            "artifact_id": artifact_id,
            "content": str(content or ""),
            "node_id": str(node_id or ""),
            "bee_id": str(bee_id or node_id or ""),
            "track": str(track or "main").strip() or "main",
            "role_slice": str(role_slice or ""),
            "stance": str(stance or "explore"),
            "latency_ms": int(latency_ms or 0),
            "cost_cny": round(float(cost_cny or 0.0), 6),
            "tokens_est": int(tokens_est or 0),
            "created_at": time.time(),
        }
        return artifact_id

    def get_artifact(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a full specimen from the background drawer (on deliver or verifier inspection)."""
        return self.artifact_store.get(str(artifact_id or "").strip())

    def emit_card(
        self,
        *,
        card_type: CardType,
        payload: str,
        concentration: float = 0.45,
        self_fit: Optional[Dict[str, Any]] = None,
        artifact_id: Optional[str] = None,
        bee_id: str = "bee-1",
        model_id: str = "",
        track: str = "main",
        depends_on: Optional[List[str]] = None,
        objective_verified: bool = False,
        card_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deposit a new epitope card into a specific track (strictly enforces single-bee <= 0.5 cap)."""
        ctype = str(card_type or "hypothesis").strip().lower()
        if ctype not in VALID_CARD_TYPES:
            ctype = "hypothesis"

        trk = str(track or "main").strip() or "main"
        deps = [str(d).strip() for d in (depends_on or []) if str(d).strip() and str(d).strip() != trk]
        if trk not in self.tracks:
            self.tracks[trk] = {"track": trk, "goal": trk, "depends_on": list(dict.fromkeys(deps)), "required": True}
        elif deps:
            merged_deps = list(dict.fromkeys([*(self.tracks[trk].get("depends_on") or []), *deps]))
            self.tracks[trk]["depends_on"] = merged_deps

        if not card_id:
            self._card_seq += 1
            card_id = f"card-{self._card_seq}"

        raw_c = max(0.0, min(1.0, float(concentration)))
        # Single-bee confidence ceiling: 1 bee alone can NEVER exceed 0.5 unless objectively verified
        if not objective_verified and ctype in ("hypothesis", "evidence"):
            capped_c = min(raw_c, SINGLE_BEE_CONCENTRATION_CAP)
        else:
            capped_c = raw_c

        sf_raw = self_fit if isinstance(self_fit, dict) else {}
        clean_self_fit = {
            "capable": bool(sf_raw.get("capable", ctype != "help")),
            "gap": clean_evidence_payload(str(sf_raw.get("gap", "") or ""), safety_ceiling=120),
        }

        card: Dict[str, Any] = {
            "id": card_id,
            "type": ctype,
            "track": trk,
            "depends_on": list(self.tracks[trk].get("depends_on") or []),
            "payload": clean_evidence_payload(payload),
            "concentration": round(capped_c, 4),
            "self_fit": clean_self_fit,
            "artifact_id": str(artifact_id) if artifact_id else None,
        }
        self.cards[card_id] = card
        self._contributors[card_id] = {str(bee_id or "bee-1")}
        self._source_models[card_id] = {str(model_id or bee_id or "unknown")}
        self._objective_verified[card_id] = bool(objective_verified)
        self._reinforced_this_round.add(card_id)

        tag_label = {"hypothesis": "假说", "evidence": "证据", "veto": "红牌", "help": "求救"}.get(ctype, ctype)
        trk_tag = f"@{trk}" if trk != "main" else ""
        self._record_ecg(
            kind=ctype,
            card_id=card_id,
            track=trk,
            text=f"[{tag_label}{trk_tag}] {card_id} ({bee_id or model_id}) C={card['concentration']:.2f} · {card['payload'][:52]}",
            concentration=card["concentration"],
        )
        if ctype == "veto" and card["payload"]:
            self.record_refractory_item(trk, card["payload"])
        return dict(card)

    def update_field(
        self,
        card_id: str,
        action: Literal["confirm", "veto", "inhibit", "boost", "objective_pass"],
        *,
        reason: str = "",
        actor_bee_id: str = "thalamus",
        actor_model_id: str = "",
        actor_stance: str = "",
        trust: float = 0.85,
        cost_penalty: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Apply synaptic concentration update + track-scoped lateral inhibition.

        Confirmation weight distinction:
        - Cross-vendor / different model confirmation -> lifts single-bee cap, uses `alpha_cross_vendor`.
        - Same-model adversarial/verify clone (distinct `bee_id` AND `stance in ("verify", "falsify")`)
          -> lifts single-bee cap, uses `alpha_same_model` (< `alpha_cross_vendor`).
        - Same `bee_id` self-confirm -> remains strictly capped at `<= 0.5`.
        """
        card = self.cards.get(card_id)
        if card is None:
            return None

        old_c = float(card["concentration"])
        trk = str(card.get("track") or "main")
        act = str(action or "confirm").strip().lower()
        stance_low = str(actor_stance or "").strip().lower()
        contrib_bees = self._contributors.setdefault(card_id, set())
        contrib_models = self._source_models.setdefault(card_id, set())

        actor_b = str(actor_bee_id or "bee-ext")
        actor_m = str(actor_model_id or "").strip()

        confirm_signal = 0.0
        veto_signal = 0.0
        effective_alpha = self.alpha
        confirmation_kind = ""

        if act in ("confirm", "boost"):
            confirm_signal = 1.0
            is_distinct_bee = actor_b not in contrib_bees
            is_cross_vendor = bool(actor_m) and (actor_m not in contrib_models)
            is_same_model_adversarial_clone = (
                is_distinct_bee
                and (not is_cross_vendor)
                and stance_low in ("verify", "falsify")
            )
            if is_cross_vendor:
                effective_alpha = self.alpha_cross_vendor
                confirmation_kind = "异源确认"
            elif is_same_model_adversarial_clone:
                effective_alpha = self.alpha_same_model
                confirmation_kind = "同源分身核验"
            else:
                effective_alpha = self.alpha_same_model
                confirmation_kind = "同源强化"

            contrib_bees.add(actor_b)
            if actor_m:
                contrib_models.add(actor_m)
        elif act == "objective_pass":
            confirm_signal = 1.2
            effective_alpha = self.alpha_cross_vendor
            confirmation_kind = "客观校验通过"
            self._objective_verified[card_id] = True
            contrib_bees.add(actor_b)
        elif act == "veto":
            veto_signal = 1.0
        elif act == "inhibit":
            new_c = round(max(0.0, old_c * LATERAL_INHIBITION_FACTOR), 4)
            card["concentration"] = new_c
            self._record_ecg(
                kind="inhibit",
                card_id=card_id,
                track=trk,
                text=f"[侧抑制@{trk}] {card_id} {old_c:.2f}→{new_c:.2f}（{clean_evidence_payload(reason or '同赛道竞争剪枝', 48)}）",
                concentration=new_c,
            )
            return dict(card)

        new_c = safe_eval_synaptic_formula(
            self.formula_expr,
            c=old_c,
            lam=self.lam,
            alpha=effective_alpha,
            beta=self.beta,
            confirm=confirm_signal,
            veto=veto_signal,
            trust=trust,
            cost_penalty=cost_penalty,
        )

        # Single-bee lock (<= 0.5) is lifted ONLY by:
        # 1) Cross-vendor confirmation (>=2 distinct models), OR
        # 2) Same-model verification/falsification clone (distinct bee_id with verify/falsify stance), OR
        # 3) Objective verification pass.
        unlocked = (
            len(contrib_models) >= 2
            or self._objective_verified.get(card_id, False)
            or (len(contrib_bees) >= 2 and (stance_low in ("verify", "falsify") or not actor_m))
        )
        if not unlocked and confirm_signal > 0:
            new_c = min(new_c, SINGLE_BEE_CONCENTRATION_CAP)

        card["concentration"] = round(max(0.0, min(1.0, new_c)), 4)
        self._reinforced_this_round.add(card_id)

        arrow = "↑" if card["concentration"] >= old_c else "↓"
        act_label = confirmation_kind or {"veto": "红牌否决"}.get(act, act)
        trk_tag = f"@{trk}" if trk != "main" else ""
        self._record_ecg(
            kind=act,
            card_id=card_id,
            track=trk,
            text=f"[{act_label}{trk_tag}] {card_id} {old_c:.2f}{arrow}{card['concentration']:.2f}"
            + (f" · {clean_evidence_payload(reason, 48)}" if reason else ""),
            concentration=card["concentration"],
        )

        if act == "veto":
            veto_summary = reason.strip() or f"{card['payload']}（已证伪否决）"
            self.record_refractory_item(trk, veto_summary)

        # Automatic track-scoped lateral inhibition when a hypothesis/evidence card breaks through
        if (
            act in ("confirm", "boost", "objective_pass")
            and card["type"] in ("hypothesis", "evidence")
            and card["concentration"] >= LATERAL_INHIBITION_TRIGGER
        ):
            self.apply_lateral_inhibition(winner_card_id=card_id, reason=f"{card_id} 同赛道高置信突破")

        return dict(card)

    def apply_lateral_inhibition(self, winner_card_id: str, reason: str = "高置信方向胜出") -> List[str]:
        """Halve concentration of competing hypothesis cards ONLY within the SAME `track`."""
        winner = self.cards.get(winner_card_id)
        if winner is None:
            return []
        winner_track = str(winner.get("track") or "main")
        inhibited: List[str] = []
        for cid, card in self.cards.items():
            if cid == winner_card_id:
                continue
            # Strict cross-track isolation: NEVER inhibit complementary cards on different tracks!
            if str(card.get("track") or "main") != winner_track:
                continue
            if card.get("type") == "hypothesis" and float(card.get("concentration", 0.0)) > 0.05:
                old_c = float(card["concentration"])
                new_c = round(old_c * LATERAL_INHIBITION_FACTOR, 4)
                card["concentration"] = new_c
                inhibited.append(cid)
                trk_tag = f"@{winner_track}" if winner_track != "main" else ""
                self._record_ecg(
                    kind="inhibit",
                    card_id=cid,
                    track=winner_track,
                    text=f"[侧抑制剪枝{trk_tag}] {cid} {old_c:.2f}→{new_c:.2f}（{clean_evidence_payload(reason, 40)}）",
                    concentration=new_c,
                )
        return inhibited

    def evaporate_unreinforced(self) -> List[str]:
        """Decay unreinforced cards by lambda at the end of an evolution round."""
        decayed: List[str] = []
        for cid, card in self.cards.items():
            if cid in self._reinforced_this_round:
                continue
            old_c = float(card.get("concentration", 0.0))
            if old_c <= 0.0:
                continue
            new_c = round(max(0.0, old_c * self.lam), 4)
            card["concentration"] = new_c
            decayed.append(cid)
            self._record_ecg(
                kind="decay",
                card_id=cid,
                track=str(card.get("track") or "main"),
                text=f"[自然挥发] {cid} {old_c:.2f}→{new_c:.2f} (λ={self.lam:.2f})",
                concentration=new_c,
            )
        self._reinforced_this_round.clear()
        return decayed

    def get_firing_card(self, track: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the highest-concentration firing card (>= 0.8), optionally scoped to one track."""
        cands = [
            c
            for c in self.cards.values()
            if c.get("type") in ("hypothesis", "evidence")
            and float(c.get("concentration", 0.0)) >= self.firing_threshold
            and c.get("artifact_id")
            and (track is None or str(c.get("track") or "main") == track)
        ]
        if not cands:
            return None
        return dict(max(cands, key=lambda c: float(c.get("concentration", 0.0))))

    def get_firing_cards_by_track(self) -> Dict[str, Dict[str, Any]]:
        """Return winning firing card per track (`track_id -> card`)."""
        winners: Dict[str, Dict[str, Any]] = {}
        for tid in self.tracks:
            fc = self.get_firing_card(track=tid)
            if fc is not None:
                winners[tid] = fc
        return winners

    def get_best_card_for_track(self, track: str) -> Optional[Dict[str, Any]]:
        """Return highest-concentration hypothesis/evidence card with an artifact for `track` (even if < 0.8 on fuse)."""
        cands = [
            c
            for c in self.cards.values()
            if str(c.get("track") or "main") == track
            and c.get("type") in ("hypothesis", "evidence")
            and c.get("artifact_id")
        ]
        if not cands:
            return None
        return dict(max(cands, key=lambda c: float(c.get("concentration", 0.0))))

    def all_required_tracks_fired(self) -> bool:
        """Return True when every required track has a card crossing the firing threshold (0.8)."""
        req = [tid for tid, meta in self.tracks.items() if meta.get("required", True)]
        if not req:
            return self.get_firing_card() is not None
        return all(self.get_firing_card(track=tid) is not None for tid in req)

    def get_ready_tracks(self, completed_tracks: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
        """Return unfired tracks whose `depends_on` upstream tracks have all fired (or completed)."""
        done = set(completed_tracks or set())
        done.update(self.get_firing_cards_by_track().keys())
        ready: List[Dict[str, Any]] = []
        for tid, meta in self.tracks.items():
            if tid in done:
                continue
            deps = list(meta.get("depends_on") or [])
            if all(d in done for d in deps):
                ready.append(dict(meta))
        return ready

    def get_upstream_evidence_cards(self, depends_on: List[str], min_concentration: float = 0.5) -> List[Dict[str, Any]]:
        """Return ONLY qualified high-confidence epitope cards from upstream `depends_on` tracks."""
        dep_set = {str(d).strip() for d in (depends_on or []) if str(d).strip()}
        if not dep_set:
            return []
        qualified: List[Dict[str, Any]] = []
        for c in sorted(self.cards.values(), key=lambda x: float(x.get("concentration", 0.0)), reverse=True):
            if str(c.get("track") or "main") not in dep_set:
                continue
            if c.get("type") not in ("hypothesis", "evidence"):
                continue
            if float(c.get("concentration", 0.0)) >= min_concentration:
                qualified.append({k: c.get(k) for k in EPITOPE_FIELDS})
        return qualified

    def assemble_track_deliverables(self) -> Tuple[str, List[Dict[str, Any]]]:
        """Extract winning full specimens per track in topological order and assemble cleanly.

        - Single `"main"` track: returns the winning artifact text verbatim (zero extra headers!).
        - Multi-track tasks: assembles each track's winning `artifact_id` full specimen cleanly
          in dependency order (`depends_on` upstream tracks first).
        """
        ordered_tracks = self._topological_track_order()
        if len(ordered_tracks) <= 1:
            tid = ordered_tracks[0] if ordered_tracks else "main"
            card = self.get_firing_card(track=tid) or self.get_best_card_for_track(tid)
            if not card or not card.get("artifact_id"):
                return "", []
            art = self.get_artifact(str(card["artifact_id"]))
            if not art:
                return "", []
            return str(art.get("content") or "").strip(), [
                {"track": tid, "card_id": card["id"], "artifact_id": card["artifact_id"], "node_id": art.get("node_id", "")}
            ]

        sections: List[str] = []
        manifest: List[Dict[str, Any]] = []
        for tid in ordered_tracks:
            card = self.get_firing_card(track=tid) or self.get_best_card_for_track(tid)
            if not card or not card.get("artifact_id"):
                continue
            art = self.get_artifact(str(card["artifact_id"]))
            if not art or not str(art.get("content") or "").strip():
                continue
            goal = str((self.tracks.get(tid) or {}).get("goal") or tid)
            sections.append(f"## {goal}\n\n{str(art['content']).strip()}")
            manifest.append(
                {
                    "track": tid,
                    "goal": goal,
                    "card_id": card["id"],
                    "artifact_id": card["artifact_id"],
                    "node_id": art.get("node_id", ""),
                    "concentration": card.get("concentration", 0.0),
                }
            )
        return "\n\n---\n\n".join(sections), manifest

    def _topological_track_order(self) -> List[str]:
        visited: Set[str] = set()
        order: List[str] = []

        def _visit(tid: str, stack: Set[str]) -> None:
            if tid in visited or tid in stack or tid not in self.tracks:
                return
            stack.add(tid)
            for dep in (self.tracks[tid].get("depends_on") or []):
                _visit(dep, stack)
            stack.discard(tid)
            visited.add(tid)
            order.append(tid)

        for tid in list(self.tracks.keys()):
            _visit(tid, set())
        return order

    def get_help_cards(self) -> List[Dict[str, Any]]:
        return [dict(c) for c in self.cards.values() if c.get("type") == "help"]

    def get_veto_cards(self) -> List[Dict[str, Any]]:
        return [dict(c) for c in self.cards.values() if c.get("type") == "veto"]

    def detect_mutual_veto_stalemate(self) -> Optional[Dict[str, Any]]:
        """Detect dual-bee mutual red-card stalemate for sovereign human decision."""
        vetos = self.get_veto_cards()
        if len(vetos) < 2:
            return None
        distinct_actors: Set[str] = set()
        for vc in vetos:
            distinct_actors.update(self._contributors.get(vc["id"], set()))
        if len(distinct_actors) < 2:
            return None
        return {
            "stalemate": True,
            "summary": "双蜂互亮红牌僵持，请人类主权拍板",
            "cards": [
                {
                    "id": vc["id"],
                    "track": vc.get("track", "main"),
                    "payload": vc["payload"],
                    "concentration": vc["concentration"],
                }
                for vc in vetos[:3]
            ],
        }

    def list_epitopes(self, track: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return strictly the lightweight epitope fields (ZERO full artifacts leaked into broadcast)."""
        out: List[Dict[str, Any]] = []
        for c in sorted(self.cards.values(), key=lambda x: float(x.get("concentration", 0.0)), reverse=True):
            if track is not None and str(c.get("track") or "main") != track:
                continue
            out.append({k: c.get(k) for k in EPITOPE_FIELDS})
        return out

    def get_compact_ecg_lines(self, max_lines: int = 5) -> List[Dict[str, Any]]:
        """Return 3~5 concise Synaptic ECG trace lines for the top collapsible UI capsule."""
        if len(self.ecg_trace) <= max_lines:
            return list(self.ecg_trace)
        return [self.ecg_trace[0], *self.ecg_trace[-(max_lines - 1) :]]

    def _record_ecg(self, *, kind: str, card_id: str, text: str, concentration: float, track: str = "main") -> None:
        self.ecg_trace.append(
            {
                "kind": kind,
                "card_id": card_id,
                "track": track,
                "text": text,
                "concentration": round(float(concentration), 4),
                "ts": round(time.time(), 3),
            }
        )
