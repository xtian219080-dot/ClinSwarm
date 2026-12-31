"""SkillRL Plasmid Workshop (`plugins/skills/*.json` & `*.md`).

Standard 5-field Skill Plasmid contract:
- name: str
- principle: str (核心策略)
- when_to_apply: str (触发条件)
- tier: "general" | "specialist"
- bbb_scope: "local_only" | "cloud_desensitized"

Enforces:
- Automatic Top-K (1~2) specialist skill retrieval to avoid context bloat.
- Adoption rate telemetry (`data/skill_stats.json`) with automatic `prune_suggested` flag.
- Hard `local_only` BBB scope check so the router blocks all cloud API calls when any
  mounted/active skill declares `bbb_scope == "local_only"`.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from kernel.config import BASE_DIR, DATA_DIR

SKILLS_DIR = BASE_DIR / "plugins" / "skills"
SKILL_STATS_PATH = DATA_DIR / "skill_stats.json"


class SkillPlasmid(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    principle: str = Field(..., min_length=1, max_length=4000)
    when_to_apply: str = Field(..., min_length=1, max_length=1000)
    tier: Literal["general", "specialist"] = "specialist"
    bbb_scope: Literal["local_only", "cloud_desensitized"] = "cloud_desensitized"
    enabled: bool = True
    source_format: Literal["json", "md"] = "json"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug or f"skill_{int(time.time())}"


def _parse_md_plasmid(path: Path) -> Optional[SkillPlasmid]:
    """Parse a Markdown skill plasmid with YAML-like frontmatter."""
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw, re.DOTALL)
    if not m:
        return None
    meta_block, body = m.group(1), m.group(2).strip()
    meta: Dict[str, Any] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().lower()
            val = v.strip().strip('"').strip("'")
            if val.lower() in ("true", "false"):
                meta[key] = val.lower() == "true"
            else:
                meta[key] = val
    meta.setdefault("id", path.stem)
    if body and not meta.get("principle"):
        meta["principle"] = body
    meta["source_format"] = "md"
    try:
        return SkillPlasmid(**meta)
    except Exception:
        return None


def _load_stats() -> Dict[str, Dict[str, Any]]:
    if not SKILL_STATS_PATH.exists():
        return {}
    try:
        data = json.loads(SKILL_STATS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_stats(stats: Dict[str, Dict[str, Any]]) -> None:
    SKILL_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SKILL_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


class SkillPlasmidWorkshop:
    def __init__(self, skills_dir: Optional[Path] = None) -> None:
        self.skills_dir = skills_dir or SKILLS_DIR
        self._skills: Dict[str, SkillPlasmid] = {}
        self.reload()

    def reload(self) -> List[Dict[str, Any]]:
        self._skills.clear()
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        for p in sorted(self.skills_dir.iterdir()):
            if p.suffix.lower() == ".json":
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    data.setdefault("id", p.stem)
                    data["source_format"] = "json"
                    sk = SkillPlasmid(**data)
                    self._skills[sk.id] = sk
                except Exception:
                    continue
            elif p.suffix.lower() == ".md":
                sk = _parse_md_plasmid(p)
                if sk:
                    self._skills[sk.id] = sk
        return self.list_skills()

    def list_skills(self) -> List[Dict[str, Any]]:
        stats = _load_stats()
        items: List[Dict[str, Any]] = []
        for sk in self._skills.values():
            st = stats.get(sk.id, {"invocations": 0, "accepted": 0, "rejected": 0})
            inv = int(st.get("invocations", 0))
            acc = int(st.get("accepted", 0))
            rej = int(st.get("rejected", 0))
            rated = acc + rej
            adoption_rate = round(acc / rated, 3) if rated > 0 else None
            prune_suggested = bool(rated >= 3 and adoption_rate is not None and adoption_rate < 0.4)
            d = sk.model_dump()
            d["stats"] = {
                "invocations": inv,
                "accepted": acc,
                "rejected": rej,
                "adoption_rate": adoption_rate,
                "prune_suggested": prune_suggested,
            }
            items.append(d)
        return items

    def get(self, skill_id: str) -> Optional[SkillPlasmid]:
        return self._skills.get(skill_id)

    def upsert(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        sid = payload.get("id") or _slugify(str(payload.get("name", "skill")))
        payload = {**payload, "id": sid, "source_format": "json"}
        sk = SkillPlasmid(**payload)
        target = self.skills_dir / f"{sk.id}.json"
        target.write_text(
            json.dumps(sk.model_dump(exclude={"source_format"}), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._skills[sk.id] = sk
        return next(item for item in self.list_skills() if item["id"] == sk.id)

    def delete(self, skill_id: str) -> bool:
        removed = False
        for ext in (".json", ".md"):
            f = self.skills_dir / f"{skill_id}{ext}"
            if f.exists():
                f.unlink()
                removed = True
        self._skills.pop(skill_id, None)
        return removed

    def record_outcome(self, skill_ids: List[str], outcome: Literal["invoked", "accepted", "rejected"]) -> None:
        if not skill_ids:
            return
        stats = _load_stats()
        for sid in skill_ids:
            st = stats.setdefault(sid, {"invocations": 0, "accepted": 0, "rejected": 0})
            if outcome == "invoked":
                st["invocations"] = int(st.get("invocations", 0)) + 1
            elif outcome == "accepted":
                st["accepted"] = int(st.get("accepted", 0)) + 1
            elif outcome == "rejected":
                st["rejected"] = int(st.get("rejected", 0)) + 1
        _save_stats(stats)

    def select_for_task(
        self,
        prompt: str,
        explicit_ids: Optional[List[str]] = None,
        top_k_specialist: int = 2,
    ) -> List[SkillPlasmid]:
        """SkillRL hierarchical retrieval: always-on general + explicit + Top-K specialists."""
        selected: Dict[str, SkillPlasmid] = {}

        # 1. Explicit user-mounted skills (even if specialist)
        for sid in explicit_ids or []:
            sk = self._skills.get(sid)
            if sk and sk.enabled:
                selected[sk.id] = sk

        # 2. Always-on general plasmids
        for sk in self._skills.values():
            if sk.enabled and sk.tier == "general":
                selected[sk.id] = sk

        # 3. Auto Top-K specialist retrieval via token/bigram overlap against when_to_apply + name
        q_tokens = self._tokenize(prompt)
        scored: List[tuple[float, SkillPlasmid]] = []
        for sk in self._skills.values():
            if not sk.enabled or sk.tier != "specialist" or sk.id in selected:
                continue
            ref_tokens = self._tokenize(f"{sk.name} {sk.when_to_apply}")
            if not q_tokens or not ref_tokens:
                continue
            overlap = len(q_tokens & ref_tokens)
            score = overlap / max(1.0, (len(q_tokens) ** 0.5) * (len(ref_tokens) ** 0.5))
            if overlap >= 2 and score >= 0.10:
                scored.append((score, sk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        for _, sk in scored[:top_k_specialist]:
            selected[sk.id] = sk

        return list(selected.values())

    @staticmethod
    def requires_local_only(skills: List[SkillPlasmid]) -> bool:
        """BBB hard gate: returns True if ANY active skill demands local_only."""
        return any(sk.bbb_scope == "local_only" for sk in skills)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        low = text.lower()
        words = set(re.findall(r"[a-z0-9_]{2,}", low))
        # Add Chinese 2-char bigrams for accurate Chinese clinical/research matching
        cjk = re.findall(r"[\u4e00-\u9fff]+", low)
        for seg in cjk:
            for i in range(len(seg) - 1):
                words.add(seg[i : i + 2])
        return words
