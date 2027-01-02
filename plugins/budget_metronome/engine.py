"""Budget Metronome Engine for Kanade (#5).

Tracks per-turn & per-model spend (CNY + USD), tokens, and latency across days and projects.
When daily or per-turn budget caps are exceeded (and auto-downgrade is enabled), automatically
substitutes expensive flagship nodes with available cost-effective cloud nodes before dispatch.
"""

from __future__ import annotations

import datetime
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.budget_metronome")

LEDGER_PATH = DATA_DIR / "budget_metronome.json"

EXPENSIVE_PATTERNS = ("opus", "sonnet", "claude", "gpt", "o1", "o3", "gemini_pro", "gemini-2.5-pro")
ECONOMY_PRIORITY = ("deepseek", "kimi", "mistral", "mimo", "minimax", "qwen", "gemini_flash")

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "daily_budget_cny": 10.0,
    "per_turn_budget_cny": 2.0,
    "warning_ratio": 0.75,
    "auto_downgrade_on_over_budget": True,
    "cny_per_usd": 7.2,
}


def _today_str() -> str:
    return datetime.date.today().isoformat()


def _is_expensive_node(node_id: str) -> bool:
    low = str(node_id or "").lower()
    if "local" in low or "mlx" in low:
        return False
    return any(p in low for p in EXPENSIVE_PATTERNS)


def _pick_economy_replacement(available_cloud_nodes: List[str]) -> Optional[str]:
    avail = [str(n) for n in (available_cloud_nodes or []) if str(n).strip()]
    for pref in ECONOMY_PRIORITY:
        for cand in avail:
            if pref in cand.lower():
                return cand
    for cand in avail:
        if not _is_expensive_node(cand):
            return cand
    return None


class BudgetMetronomeEngine:
    def __init__(self, ledger_path: Optional[Path] = None) -> None:
        self.ledger_path = ledger_path or LEDGER_PATH
        self._config: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self._records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        try:
            if self.ledger_path.exists():
                raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg = raw.get("config")
                    if isinstance(cfg, dict):
                        self._config.update(cfg)
                    recs = raw.get("records")
                    if isinstance(recs, list):
                        self._records = [r for r in recs if isinstance(r, dict)][-500:]
        except Exception as exc:
            logger.warning("Failed to load budget_metronome ledger: %s", exc)

    def _save(self) -> None:
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger_path.write_text(
                json.dumps(
                    {"config": self._config, "records": self._records[-500:]},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save budget_metronome ledger: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._config.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._config["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            return dict(self._config)
        if "enabled" in updates:
            self._config["enabled"] = bool(updates["enabled"])
        if "daily_budget_cny" in updates:
            self._config["daily_budget_cny"] = max(0.1, min(10000.0, float(updates["daily_budget_cny"])))
        if "per_turn_budget_cny" in updates:
            self._config["per_turn_budget_cny"] = max(0.05, min(1000.0, float(updates["per_turn_budget_cny"])))
        if "warning_ratio" in updates:
            self._config["warning_ratio"] = max(0.1, min(0.99, float(updates["warning_ratio"])))
        if "auto_downgrade_on_over_budget" in updates:
            self._config["auto_downgrade_on_over_budget"] = bool(updates["auto_downgrade_on_over_budget"])
        if "cny_per_usd" in updates:
            self._config["cny_per_usd"] = max(1.0, min(20.0, float(updates["cny_per_usd"])))
        self._save()
        return dict(self._config)

    def record_turn(self, turn_record: Dict[str, Any]) -> None:
        if not isinstance(turn_record, dict):
            return
        node_metrics = [m for m in (turn_record.get("node_metrics") or []) if isinstance(m, dict)]
        spent_cny = float(turn_record.get("spent_cny") or 0.0)
        if spent_cny <= 0 and node_metrics:
            spent_cny = sum(float(m.get("cost_cny") or 0.0) for m in node_metrics)
        # Skip empty synthetic feedback records without metrics/cost
        if not node_metrics and spent_cny <= 0 and not turn_record.get("total_ms"):
            return
        rec = {
            "ts": round(time.time(), 2),
            "date": _today_str(),
            "turn_id": str(turn_record.get("turn_id") or ""),
            "project_id": str(turn_record.get("project_id") or "default"),
            "rhythm_id": str(turn_record.get("rhythm_id") or ""),
            "spent_cny": round(spent_cny, 6),
            "total_ms": int(turn_record.get("total_ms") or 0),
            "node_metrics": node_metrics,
        }
        self._records.append(rec)
        self._records = self._records[-500:]
        self._save()

    def get_today_spend_cny(self) -> float:
        today = _today_str()
        return round(
            sum(float(r.get("spent_cny") or 0.0) for r in self._records if r.get("date") == today),
            6,
        )

    def check_and_adjust_nodes(
        self,
        *,
        candidate_nodes: List[str],
        available_cloud_nodes: List[str],
        turn_spent_cny: float = 0.0,
    ) -> Dict[str, Any]:
        if not self.is_enabled() or not self._config.get("auto_downgrade_on_over_budget", True):
            return {"nodes": list(candidate_nodes), "ecg_notes": []}

        today_cny = self.get_today_spend_cny()
        daily_cap = float(self._config.get("daily_budget_cny") or 10.0)
        turn_cap = float(self._config.get("per_turn_budget_cny") or 2.0)

        over_daily = today_cny >= daily_cap
        over_turn = float(turn_spent_cny or 0.0) >= turn_cap
        if not (over_daily or over_turn):
            return {"nodes": list(candidate_nodes), "ecg_notes": []}

        econ = _pick_economy_replacement(available_cloud_nodes)
        if not econ:
            return {"nodes": list(candidate_nodes), "ecg_notes": []}

        adjusted: List[str] = []
        swapped: List[str] = []
        for nid in candidate_nodes:
            if _is_expensive_node(nid) and nid != econ:
                adjusted.append(econ)
                swapped.append(f"{nid}→{econ}")
            else:
                adjusted.append(nid)
        # Preserve order & deduplicate
        adjusted = list(dict.fromkeys(adjusted))
        if not swapped:
            return {"nodes": list(candidate_nodes), "ecg_notes": []}

        reason = (
            f"今日支出 ¥{today_cny:.2f} ≥ 日预算 ¥{daily_cap:.2f}"
            if over_daily
            else f"单轮支出 ¥{turn_spent_cny:.2f} ≥ 单轮上限 ¥{turn_cap:.2f}"
        )
        return {
            "nodes": adjusted,
            "ecg_notes": [f"💰 预算节拍器自动降级（{reason}）：{', '.join(swapped)}"],
        }

    def clear_ledger(self, today_only: bool = False) -> None:
        if today_only:
            today = _today_str()
            self._records = [r for r in self._records if r.get("date") != today]
        else:
            self._records = []
        self._save()

    def get_dashboard(self) -> Dict[str, Any]:
        today = _today_str()
        rate = float(self._config.get("cny_per_usd") or 7.2)
        daily_cap = float(self._config.get("daily_budget_cny") or 10.0)
        warn_ratio = float(self._config.get("warning_ratio") or 0.75)

        today_cny = self.get_today_spend_cny()
        usage_ratio = round(today_cny / daily_cap, 4) if daily_cap > 0 else 0.0
        if usage_ratio >= 1.0:
            budget_state = "over_budget"
        elif usage_ratio >= warn_ratio:
            budget_state = "warning"
        else:
            budget_state = "healthy"

        # 7-day trend
        day_buckets: Dict[str, Dict[str, Any]] = {}
        today_dt = datetime.date.today()
        for offset in range(6, -1, -1):
            d = (today_dt - datetime.timedelta(days=offset)).isoformat()
            day_buckets[d] = {"date": d, "spent_cny": 0.0, "turns": 0, "tokens": 0}

        model_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"node_id": "", "calls": 0, "ok_calls": 0, "tokens": 0, "cost_cny": 0.0, "latency_sum": 0}
        )
        proj_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"project_id": "", "turns": 0, "cost_cny": 0.0}
        )

        total_cny = 0.0
        total_tokens = 0
        for rec in self._records:
            c = float(rec.get("spent_cny") or 0.0)
            total_cny += c
            d = str(rec.get("date") or "")
            pid = str(rec.get("project_id") or "default")
            proj_stats[pid]["project_id"] = pid
            proj_stats[pid]["turns"] += 1
            proj_stats[pid]["cost_cny"] += c

            rec_tokens = 0
            for m in (rec.get("node_metrics") or []):
                if not isinstance(m, dict):
                    continue
                nid = str(m.get("node_id") or "unknown")
                tk = int(m.get("tokens_est") or 0)
                rec_tokens += tk
                st = model_stats[nid]
                st["node_id"] = nid
                st["calls"] += 1
                if m.get("ok"):
                    st["ok_calls"] += 1
                st["tokens"] += tk
                st["cost_cny"] += float(m.get("cost_cny") or 0.0)
                st["latency_sum"] += int(m.get("latency_ms") or 0)
            total_tokens += rec_tokens
            if d in day_buckets:
                day_buckets[d]["spent_cny"] = round(day_buckets[d]["spent_cny"] + c, 4)
                day_buckets[d]["turns"] += 1
                day_buckets[d]["tokens"] += rec_tokens

        by_model = []
        for st in model_stats.values():
            calls = max(1, st["calls"])
            by_model.append(
                {
                    "node_id": st["node_id"],
                    "calls": st["calls"],
                    "tokens": st["tokens"],
                    "cost_cny": round(st["cost_cny"], 4),
                    "cost_usd": round(st["cost_cny"] / rate, 4),
                    "avg_latency_ms": int(st["latency_sum"] / calls),
                    "ok_rate": round(st["ok_calls"] / calls, 3),
                }
            )
        by_model.sort(key=lambda x: (-x["cost_cny"], -x["calls"]))

        by_project = [
            {
                "project_id": p["project_id"],
                "turns": p["turns"],
                "cost_cny": round(p["cost_cny"], 4),
                "cost_usd": round(p["cost_cny"] / rate, 4),
            }
            for p in proj_stats.values()
        ]
        by_project.sort(key=lambda x: -x["cost_cny"])

        return {
            "enabled": self.is_enabled(),
            "config": dict(self._config),
            "today_date": today,
            "today_cny": round(today_cny, 4),
            "today_usd": round(today_cny / rate, 4),
            "daily_budget_cny": daily_cap,
            "daily_budget_usd": round(daily_cap / rate, 4),
            "usage_ratio": usage_ratio,
            "budget_state": budget_state,
            "total_turns": len(self._records),
            "total_cny": round(total_cny, 4),
            "total_usd": round(total_cny / rate, 4),
            "total_tokens": total_tokens,
            "last_7_days": list(day_buckets.values()),
            "by_model": by_model,
            "by_project": by_project[:12],
        }
