"""Stanford MinionS Persistent Background Batch Queue (`data/jobs.db`).

Features:
1. SQLite persistence for jobs & per-item checkpoints -> seamless resume after sleep/restart.
2. MinionS Dynamic Multi-Round Funnel:
   - Round 1: Bite-sized local MLX micro-tasks outputting strict JSON (with deterministic fallback).
   - Deterministic Python quantitative statistics (sample size sums, design counts — never LLM math).
   - Sufficiency Gate: triggers Early Stop when sufficient, or dispatches targeted Round 2 only on
     incomplete items, strictly protected by the ATP budget hard fuse.
3. macOS native `caffeinate -i` guard during local MLX batch execution (released immediately on exit).
4. `execution_mode: "local_funnel" | "cloud_batch"`, standard Batch JSONL export & `external_batch_id`,
   plus Markdown and CSV exports.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from kernel.config import DATA_DIR, load_settings
from kernel.doctors_adapter import DoctorsAdapter
from kernel.memory import sanitize_for_cloud

logger = logging.getLogger("helix.luma.jobs")

JOBS_DB_PATH = DATA_DIR / "jobs.db"


class _CaffeinateGuard:
    """Prevent idle system sleep on macOS (`caffeinate -i`) while allowing display sleep."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[Any]] = None

    def __enter__(self) -> "_CaffeinateGuard":
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            try:
                self._proc = subprocess.Popen(
                    ["caffeinate", "-i"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                logger.warning("Failed to start caffeinate: %s", exc)
        return self

    def __exit__(self, *args: Any) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def _extract_json_block(raw: str) -> Optional[Dict[str, Any]]:
    """Extract first valid JSON object from LLM output."""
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


def _deterministic_micro_extract(text: str, instruction: str) -> Dict[str, Any]:
    """Deterministic zero-cost fallback extractor when local MLX is offline or emits invalid JSON."""
    low = text.lower()
    # Extract sample size patterns like N=120, n = 45, 样本量 80, 120 patients/例
    n_val: Optional[int] = None
    for pat in (
        r"\bn\s*[=:]\s*(\d{1,6})\b",
        r"样本量[^\d]{0,4}(\d{1,6})",
        r"(\d{1,6})\s*(?:例|名患者|patients|subjects|participants)",
    ):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            n_val = int(m.group(1))
            break

    design = "未明确"
    for key, label in (
        ("rct", "RCT"),
        ("随机对照", "RCT"),
        ("randomized", "RCT"),
        ("meta", "Meta-Analysis"),
        ("荟萃", "Meta-Analysis"),
        ("cohort", "队列研究"),
        ("队列", "队列研究"),
        ("case-control", "病例对照"),
        ("病例对照", "病例对照"),
    ):
        if key in low:
            design = label
            break

    # Relevance heuristic
    q_words = [w for w in re.findall(r"[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}", instruction.lower()) if len(w) >= 2]
    hits = sum(1 for w in q_words[:10] if w in low)
    relevant = True if not q_words else (hits >= 1 or n_val is not None)
    missing_detail = (n_val is None) or (design == "未明确")

    return {
        "relevant": relevant,
        "sample_size": n_val,
        "study_design": design,
        "key_finding": text.strip().replace("\n", " ")[:140],
        "missing_detail": missing_detail,
        "extractor": "deterministic_fallback",
    }


def compute_deterministic_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pure Python quantitative aggregation (never delegates math to LLMs)."""
    total = len(items)
    done_items = [it for it in items if it.get("status") == "done"]
    relevant_count = 0
    sample_sizes: List[int] = []
    designs: Counter[str] = Counter()
    missing_detail_count = 0

    for it in done_items:
        ext = it.get("extracted") or {}
        if ext.get("relevant"):
            relevant_count += 1
        n = ext.get("sample_size")
        if isinstance(n, (int, float)) and n > 0:
            sample_sizes.append(int(n))
        designs[str(ext.get("study_design") or "未明确")] += 1
        if ext.get("missing_detail"):
            missing_detail_count += 1

    return {
        "total_items": total,
        "completed_items": len(done_items),
        "relevant_count": relevant_count,
        "relevant_rate": round(relevant_count / max(1, len(done_items)), 3),
        "total_sample_size": sum(sample_sizes),
        "studies_with_n": len(sample_sizes),
        "avg_sample_size": round(sum(sample_sizes) / len(sample_sizes), 1) if sample_sizes else 0.0,
        "design_distribution": dict(designs),
        "missing_detail_count": missing_detail_count,
    }


class BatchJobManager:
    def __init__(self, adapter: DoctorsAdapter, db_path: Optional[Path] = None) -> None:
        self.adapter = adapter
        self.db_path = db_path or JOBS_DB_PATH
        self._running_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    hypothesis TEXT DEFAULT '',
                    execution_mode TEXT NOT NULL DEFAULT 'local_funnel',
                    status TEXT NOT NULL DEFAULT 'pending',
                    budget_limit_cny REAL NOT NULL DEFAULT 0.05,
                    spent_cny REAL NOT NULL DEFAULT 0.0,
                    round_num INTEGER NOT NULL DEFAULT 1,
                    early_stopped INTEGER NOT NULL DEFAULT 0,
                    external_batch_id TEXT DEFAULT '',
                    summary_json TEXT DEFAULT '{}',
                    final_markdown TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS job_items (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    input_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    round_done INTEGER NOT NULL DEFAULT 0,
                    extracted_json TEXT DEFAULT '{}',
                    error TEXT DEFAULT '',
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );
                """
            )

    def create_job(
        self,
        title: str,
        instruction: str,
        items: List[str],
        hypothesis: str = "",
        execution_mode: Literal["local_funnel", "cloud_batch"] = "local_funnel",
        budget_limit_cny: Optional[float] = None,
    ) -> Dict[str, Any]:
        clean_items = [x.strip() for x in items if x and x.strip()]
        if not clean_items:
            raise ValueError("批量任务至少需要 1 条待处理条目。")
        now = time.time()
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        limit = float(budget_limit_cny) if budget_limit_cny is not None else load_settings().budget_limit_cny

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, title, instruction, hypothesis, execution_mode, status,
                    budget_limit_cny, spent_cny, round_num, early_stopped,
                    external_batch_id, summary_json, final_markdown, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?, 0.0, 1, 0, '', '{}', '', ?, ?)
                """,
                (job_id, title.strip() or "批量实验任务", instruction.strip(), hypothesis.strip(), execution_mode, limit, now, now),
            )
            for idx, text in enumerate(clean_items):
                conn.execute(
                    """
                    INSERT INTO job_items (id, job_id, idx, input_text, status, round_done, extracted_json, error, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', 0, '{}', '', ?)
                    """,
                    (f"item-{uuid.uuid4().hex[:8]}", job_id, idx, text, now),
                )
        return self.get_job(job_id)  # type: ignore[return-value]

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["summary"] = json.loads(d.pop("summary_json") or "{}")
                d["early_stopped"] = bool(d["early_stopped"])
                cnt = conn.execute(
                    "SELECT COUNT(*) AS total, SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS done FROM job_items WHERE job_id=?",
                    (d["id"],),
                ).fetchone()
                d["total_items"] = int(cnt["total"] or 0)
                d["done_items"] = int(cnt["done"] or 0)
                out.append(d)
            return out

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["summary"] = json.loads(d.pop("summary_json") or "{}")
            d["early_stopped"] = bool(d["early_stopped"])
            item_rows = conn.execute(
                "SELECT * FROM job_items WHERE job_id = ? ORDER BY idx ASC", (job_id,)
            ).fetchall()
            items = []
            for ir in item_rows:
                it = dict(ir)
                it["extracted"] = json.loads(it.pop("extracted_json") or "{}")
                items.append(it)
            d["items"] = items
            d["total_items"] = len(items)
            d["done_items"] = sum(1 for it in items if it["status"] == "done")
            return d

    def set_external_batch_id(self, job_id: str, external_batch_id: str) -> Dict[str, Any]:
        with self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET external_batch_id = ?, updated_at = ? WHERE id = ?",
                (external_batch_id.strip(), time.time(), job_id),
            )
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"未找到任务: {job_id}")
        return job

    def start_job_background(self, job_id: str) -> None:
        if job_id in self._running_tasks and not self._running_tasks[job_id].done():
            return
        task = asyncio.create_task(self.run_job(job_id))
        self._running_tasks[job_id] = task

    def resume_unfinished_jobs(self) -> List[str]:
        """Auto-resume jobs interrupted by sleep/crash/restart from SQLite checkpoints."""
        resumed: List[str] = []
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status IN ('pending', 'running') AND execution_mode = 'local_funnel'"
            ).fetchall()
        for r in rows:
            jid = str(r["id"])
            self.start_job_background(jid)
            resumed.append(jid)
        return resumed

    async def run_job(self, job_id: str) -> Dict[str, Any]:
        """Execute MinionS dynamic multi-round funnel with SQLite checkpointing & caffeinate."""
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"未找到任务: {job_id}")

        if job["execution_mode"] == "cloud_batch":
            # Cloud batch mode prepares standard JSONL without running local MLX loop
            with self._conn() as conn:
                conn.execute(
                    "UPDATE jobs SET status = 'paused', updated_at = ? WHERE id = ?",
                    (time.time(), job_id),
                )
            return self.get_job(job_id)  # type: ignore[return-value]

        settings = load_settings()
        limit_cny = float(job["budget_limit_cny"])
        spent_cny = float(job["spent_cny"])
        instruction = job["instruction"]
        hypothesis = job.get("hypothesis", "")

        with self._conn() as conn:
            conn.execute("UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ?", (time.time(), job_id))

        with _CaffeinateGuard():
            # --- Round 1: Bite-sized Local MLX micro-tasks (strict JSON) ---
            for it in job["items"]:
                if it["status"] == "done":
                    continue  # SQLite checkpoint resume: skip already completed items!

                micro_prompt = (
                    f"任务要求：{instruction}\n"
                    + (f"重点验证假设：{hypothesis}\n" if hypothesis else "")
                    + f"待筛选条目：\n{it['input_text']}\n\n"
                    + '请严格仅输出一个 JSON 对象，格式：{"relevant": true/false, "sample_size": 整数或null, "study_design": "RCT/队列研究/病例对照/Meta-Analysis/未明确", "key_finding": "一句话结论", "missing_detail": true/false}'
                )
                mlx_res = await self.adapter.call_local_mlx(
                    prompt=micro_prompt,
                    system_prompt="你是本地零成本微任务筛选器，只输出合法 JSON。",
                    settings=settings,
                    max_tokens=300,
                )
                parsed = _extract_json_block(mlx_res.content) if mlx_res.ok else None
                if parsed is None:
                    parsed = _deterministic_micro_extract(it["input_text"], instruction)
                else:
                    parsed["extractor"] = f"local_mlx ({mlx_res.model_used or 'local'})"

                item_status = "needs_round2" if parsed.get("missing_detail") else "done"
                with self._conn() as conn:
                    conn.execute(
                        "UPDATE job_items SET status = ?, round_done = 1, extracted_json = ?, updated_at = ? WHERE id = ?",
                        (item_status, json.dumps(parsed, ensure_ascii=False), time.time(), it["id"]),
                    )

            # --- Step 2: Deterministic Python Quantitative Stats ---
            refreshed = self.get_job(job_id)
            assert refreshed is not None
            round2_candidates = [it for it in refreshed["items"] if it["status"] == "needs_round2"]

            # --- Step 3: MinionS Sufficiency Gate (Early Stop vs Targeted Round 2) ---
            early_stopped = False
            round_num = 1
            if not round2_candidates:
                early_stopped = True
            else:
                # Targeted Round 2 ONLY on items with missing_detail, protected by budget fuse
                round_num = 2
                for it in round2_candidates:
                    if spent_cny >= limit_cny:
                        with self._conn() as conn:
                            conn.execute(
                                "UPDATE jobs SET status = 'fuse_tripped', spent_cny = ?, updated_at = ? WHERE id = ?",
                                (spent_cny, time.time(), job_id),
                            )
                        break

                    # Free local MLX targeted follow-up first
                    followup_prompt = (
                        f"请仅从以下文本中补查缺失的【样本量(sample_size)】与【研究设计(study_design)】，严格输出 JSON：\n{it['input_text']}"
                    )
                    r2_res = await self.adapter.call_local_mlx(
                        prompt=followup_prompt,
                        system_prompt="你是精准补查助手，只输出 JSON。",
                        settings=settings,
                        max_tokens=220,
                    )
                    prev_ext = dict(it.get("extracted") or {})
                    r2_json = _extract_json_block(r2_res.content) if r2_res.ok else None
                    if r2_json:
                        for k in ("sample_size", "study_design", "key_finding"):
                            if r2_json.get(k) not in (None, "", "未明确"):
                                prev_ext[k] = r2_json[k]
                    prev_ext["missing_detail"] = False
                    prev_ext["round2_checked"] = True
                    with self._conn() as conn:
                        conn.execute(
                            "UPDATE job_items SET status = 'done', round_done = 2, extracted_json = ?, updated_at = ? WHERE id = ?",
                            (json.dumps(prev_ext, ensure_ascii=False), time.time(), it["id"]),
                        )

            # Final deterministic Python aggregation & cloud supervisor check (budget-guarded)
            final_job = self.get_job(job_id)
            assert final_job is not None
            # Mark any remaining needs_round2 as done for stats consistency
            stats = compute_deterministic_stats(final_job["items"])

            # Optional 1-shot cloud supervisor synthesis if budget permits
            cloud_note = ""
            if spent_cny < limit_cny and final_job["status"] != "fuse_tripped":
                safe_inst, _ = sanitize_for_cloud(instruction, strict_reject=False)
                sup_prompt = (
                    f"已完成本地 MinionS 漏斗筛选，Python 确定性统计如下：\n"
                    f"{json.dumps(stats, ensure_ascii=False)}\n"
                    f"任务目标：{safe_inst}\n"
                    f"请用 3 句话给出高层科研结论与质量复核（禁止篡改上述数字）。"
                )
                sup_res = await self.adapter.call_cloud_node(
                    node_id="deepseek",
                    prompt=sup_prompt,
                    system_prompt="你是 MinionS 云端复核督导，严格尊重 Python 确定性统计结果。",
                    settings=settings,
                    timeout_sec=min(settings.node_timeout_sec, 15.0),
                )
                spent_cny = round(spent_cny + sup_res.cost_cny, 6)
                if sup_res.ok and sup_res.content:
                    cloud_note = sup_res.content.strip()

            final_md = self._build_job_markdown(final_job, stats, early_stopped, round_num, spent_cny, cloud_note)
            final_status = "fuse_tripped" if spent_cny >= limit_cny else "completed"

            with self._conn() as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, spent_cny = ?, round_num = ?, early_stopped = ?,
                        summary_json = ?, final_markdown = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        final_status,
                        spent_cny,
                        round_num,
                        1 if early_stopped else 0,
                        json.dumps(stats, ensure_ascii=False),
                        final_md,
                        time.time(),
                        job_id,
                    ),
                )
        return self.get_job(job_id)  # type: ignore[return-value]

    def _build_job_markdown(
        self,
        job: Dict[str, Any],
        stats: Dict[str, Any],
        early_stopped: bool,
        round_num: int,
        spent_cny: float,
        cloud_note: str,
    ) -> str:
        lines = [
            f"### 🧪 MinionS 批量实验报告 · {job['title']}",
            f"- **执行轮次**：Round {round_num} {'（⚡ 信息充分，已触发 Early Stop 省钱收口）' if early_stopped else '（已完成第 2 轮精准补查）'}",
            f"- **ATP 实际花费**：`¥{spent_cny:.4f}` / `¥{job['budget_limit_cny']:.3f}`",
            "",
            "#### 1. Python 确定性量化统计（零大模型幻觉算术）",
            f"- 总条目数：**{stats['total_items']}** | 已完成：**{stats['completed_items']}**",
            f"- 纳入相关条目：**{stats['relevant_count']}**（纳入率 `{stats['relevant_rate']*100:.1f}%`）",
            f"- 累计样本量 N：**{stats['total_sample_size']}**（含样本量条目 `{stats['studies_with_n']}`，均值 `{stats['avg_sample_size']}`）",
            f"- 研究设计分布：`{json.dumps(stats['design_distribution'], ensure_ascii=False)}`",
        ]
        if cloud_note:
            lines += ["", "#### 2. 云端督导复核结论", cloud_note]
        lines += ["", "#### 3. 逐条结构化结果"]
        for it in job["items"]:
            ext = it.get("extracted") or {}
            rel = "✅ 纳入" if ext.get("relevant") else "➖ 排除"
            lines.append(
                f"- **#{it['idx']+1}** [{rel}] 设计=`{ext.get('study_design', '未明确')}` · N=`{ext.get('sample_size')}` · {ext.get('key_finding', '')}"
            )
        return "\n".join(lines)

    def export_csv(self, job_id: str) -> str:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"未找到任务: {job_id}")
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["idx", "status", "round_done", "relevant", "sample_size", "study_design", "key_finding", "extractor"])
        for it in job["items"]:
            ext = it.get("extracted") or {}
            writer.writerow(
                [
                    it["idx"] + 1,
                    it["status"],
                    it["round_done"],
                    ext.get("relevant"),
                    ext.get("sample_size"),
                    ext.get("study_design"),
                    ext.get("key_finding"),
                    ext.get("extractor", ""),
                ]
            )
        return buf.getvalue()

    def export_cloud_batch_jsonl(self, job_id: str, model: str = "deepseek-chat") -> str:
        """Export standard OpenAI-compatible Batch API JSONL for offline cloud batch submission."""
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"未找到任务: {job_id}")
        lines: List[str] = []
        safe_inst, _ = sanitize_for_cloud(job["instruction"], strict_reject=False)
        for it in job["items"]:
            safe_input, _ = sanitize_for_cloud(it["input_text"], strict_reject=False)
            row = {
                "custom_id": f"{job_id}-{it['idx']}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "你是结构化科研文献筛选助手，只输出 JSON。"},
                        {"role": "user", "content": f"指令：{safe_inst}\n\n条目：{safe_input}"},
                    ],
                    "temperature": 0.2,
                },
            }
            lines.append(json.dumps(row, ensure_ascii=False))
        return "\n".join(lines) + "\n"
