"""Persistent Daily & Monthly ATP Billing Ledger (v0.2.3).

Records every node invocation's cost_cny, tokens_est, and category into
`data/billing_ledger.jsonl` and aggregates accurate local-date Daily & Monthly bills
for the Settings panel (`今日当前账单` / `本月当前账单`).
"""

from __future__ import annotations

import datetime
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

BILLING_LEDGER_PATH = DATA_DIR / "billing_ledger.jsonl"


def ensure_billing_file() -> None:
    BILLING_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not BILLING_LEDGER_PATH.exists():
        BILLING_LEDGER_PATH.write_text("", encoding="utf-8")


def record_billing_entry(
    node_id: str,
    cost_cny: float,
    tokens_est: int = 0,
    source: str = "swarm_run",
    run_id: Optional[str] = None,
    is_local: bool = False,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Append a single billable (or ¥0 local) event to `data/billing_ledger.jsonl`."""
    ensure_billing_file()
    now_dt = datetime.datetime.now()
    entry = {
        "ts": round(time.time(), 2),
        "date": now_dt.strftime("%Y-%m-%d"),
        "month": now_dt.strftime("%Y-%m"),
        "node_id": str(node_id or "unknown"),
        "cost_cny": round(max(0.0, float(cost_cny or 0.0)), 6),
        "tokens_est": max(0, int(tokens_est or 0)),
        "source": str(source or "swarm_run"),
        "run_id": run_id,
        "session_id": (str(session_id).strip() if session_id else None),
        "is_local": bool(is_local),
    }
    with BILLING_LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def get_session_spent_cny(session_id: Optional[str]) -> float:
    """Return cumulative cost (CNY) across all prior turns in a given session_id."""
    sid = str(session_id or "").strip()
    if not sid:
        return 0.0
    total = 0.0
    for r in _read_ledger():
        if str(r.get("session_id") or "").strip() == sid:
            total += float(r.get("cost_cny") or 0.0)
    return round(total, 6)


def _read_ledger() -> List[Dict[str, Any]]:
    ensure_billing_file()
    rows: List[Dict[str, Any]] = []
    try:
        for ln in BILLING_LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    except Exception:
        return []
    return rows


def get_billing_summary(today_str: Optional[str] = None, month_str: Optional[str] = None) -> Dict[str, Any]:
    """Compute Daily (`今日当前账单`) and Monthly (`本月当前账单`) spend summaries."""
    now_dt = datetime.datetime.now()
    day_key = today_str or now_dt.strftime("%Y-%m-%d")
    mon_key = month_str or now_dt.strftime("%Y-%m")

    rows = _read_ledger()

    today_cny = 0.0
    today_calls = 0
    today_local_calls = 0
    today_by_node: Dict[str, float] = {}

    month_cny = 0.0
    month_calls = 0
    month_local_calls = 0
    month_by_node: Dict[str, float] = {}

    all_time_cny = 0.0

    for r in rows:
        cost = float(r.get("cost_cny") or 0.0)
        nid = str(r.get("node_id") or "unknown")
        is_local = bool(r.get("is_local", False)) or cost <= 0.0 and nid in ("local_mlx", "medgemma")
        r_date = str(r.get("date") or "")
        r_month = str(r.get("month") or r_date[:7])

        all_time_cny += cost
        if r_month == mon_key:
            month_cny += cost
            month_calls += 1
            if is_local:
                month_local_calls += 1
            month_by_node[nid] = round(month_by_node.get(nid, 0.0) + cost, 6)
        if r_date == day_key:
            today_cny += cost
            today_calls += 1
            if is_local:
                today_local_calls += 1
            today_by_node[nid] = round(today_by_node.get(nid, 0.0) + cost, 6)

    return {
        "today_date": day_key,
        "today_cny": round(today_cny, 4),
        "today_calls": today_calls,
        "today_local_calls": today_local_calls,
        "today_by_node": today_by_node,
        "month_key": mon_key,
        "month_cny": round(month_cny, 4),
        "month_calls": month_calls,
        "month_local_calls": month_local_calls,
        "month_by_node": month_by_node,
        "all_time_cny": round(all_time_cny, 4),
        "total_records": len(rows),
    }
