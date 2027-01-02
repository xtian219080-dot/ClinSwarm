"""Clinical & Personal Privacy Redaction Firewall Engine for Kanade (#6).

100% local deterministic PII/PHI redaction before cloud dispatch, with reversible
per-turn placeholder restoration (`[患者A]`, `[手机号1]`, `[病历号1]`, `[证件号1]`,
`[邮箱1]`, `[密钥1]`, `[敏感词1]`) when the cloud reply returns.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.privacy_shield")

CONFIG_PATH = DATA_DIR / "privacy_shield.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "auto_restore": True,
    "rules": {
        "api_key": True,
        "id_card": True,
        "phone": True,
        "email": True,
        "mrn": True,
        "patient_name": True,
    },
    "custom_terms": [],
    "stats": {
        "total_redactions": 0,
        "turns_protected": 0,
    },
}

NON_NAME_CLINICAL_WORDS = {
    "一般", "目前", "既往", "否认", "无殊", "清醒", "神志", "体温", "血压", "心率",
    "呼吸", "意识", "情况", "病情", "症状", "体征", "主诉", "现病史", "入院", "出院",
    "查体", "提示", "考虑", "诊断", "治疗", "需要", "可能", "出现", "表现", "已经",
    "持续", "伴有", "合并", "自诉", "因", "于", "近", "有", "无", "呈", "可见",
    "未见", "正常", "异常", "明显", "轻度", "中度", "重度", "急性", "慢性", "老年",
    "中年", "青年", "儿童", "女性", "男性", "术前", "术后", "今天", "昨日", "昨天",
}

RE_API_KEY = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{25,}|xox[baprs]-[A-Za-z0-9-]{16,})"
)
RE_ID_CARD = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
RE_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_MRN = re.compile(
    r"((?:住院号|病历号|门诊号|就诊卡号|登记号|床号|MRN|Patient\s*ID)\s*[：:=#]?\s*)([A-Za-z0-9_-]{4,24})",
    re.IGNORECASE,
)
RE_PATIENT_NAME = re.compile(
    r"((?:患者|病人|姓名|主治医师|管床医生|家属)\s*[：:]\s*|(?<!非)(?:患者|病人))([\u4e00-\u9fa5]{2,3})(?=[\s，。、,;；：:（）()男女性岁在于因的系为来到被与和及\[]|$)"
)


class PrivacyShieldEngine:
    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or CONFIG_PATH
        self._config: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            if self.config_path.exists():
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k in ("enabled", "auto_restore", "custom_terms"):
                        if k in raw:
                            cfg[k] = raw[k]
                    if isinstance(raw.get("rules"), dict):
                        cfg["rules"].update(raw["rules"])
                    if isinstance(raw.get("stats"), dict):
                        cfg["stats"].update(raw["stats"])
        except Exception:
            pass
        return cfg

    def _save_config(self) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(
                json.dumps(self._config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save privacy_shield config: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._config.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._config["enabled"] = bool(enabled)
        self._save_config()
        return self.is_enabled()

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            return self.get_status()
        if "enabled" in updates:
            self._config["enabled"] = bool(updates["enabled"])
        if "auto_restore" in updates:
            self._config["auto_restore"] = bool(updates["auto_restore"])
        if isinstance(updates.get("rules"), dict):
            for k in DEFAULT_CONFIG["rules"]:
                if k in updates["rules"]:
                    self._config["rules"][k] = bool(updates["rules"][k])
        if isinstance(updates.get("custom_terms"), list):
            cleaned = []
            seen = set()
            for t in updates["custom_terms"]:
                s = str(t or "").strip()
                if len(s) >= 2 and s not in seen:
                    seen.add(s)
                    cleaned.append(s)
            self._config["custom_terms"] = cleaned[:100]
        self._save_config()
        return self.get_status()

    def redact_text(
        self,
        text: str,
        *,
        forward_map: Optional[Dict[str, str]] = None,
        reverse_map: Optional[Dict[str, str]] = None,
        counters: Optional[Dict[str, int]] = None,
    ) -> Tuple[str, Dict[str, str], Dict[str, int]]:
        """Deterministically redact PII/PHI in `text` and populate reversible maps."""
        if not text:
            return text, (reverse_map if reverse_map is not None else {}), {}

        fwd = forward_map if forward_map is not None else {}
        rev = reverse_map if reverse_map is not None else {}
        cnt = counters if counters is not None else {}
        hit_counts: Dict[str, int] = {}
        rules = self._config.get("rules") or {}

        def _alloc(cat: str, raw_val: str, label: str, alpha: bool = False) -> str:
            if raw_val in fwd:
                hit_counts[cat] = hit_counts.get(cat, 0) + 1
                return fwd[raw_val]
            idx = cnt.get(cat, 0) + 1
            cnt[cat] = idx
            if alpha:
                suffix = chr(ord("A") + (idx - 1) % 26) + (str((idx - 1) // 26) if idx > 26 else "")
            else:
                suffix = str(idx)
            token = f"[{label}{suffix}]"
            fwd[raw_val] = token
            rev[token] = raw_val
            hit_counts[cat] = hit_counts.get(cat, 0) + 1
            return token

        out = str(text)

        # 1. Custom user terms (longest first to avoid partial collisions)
        custom_terms = sorted(
            [str(t).strip() for t in (self._config.get("custom_terms") or []) if len(str(t).strip()) >= 2],
            key=len,
            reverse=True,
        )
        for term in custom_terms:
            if term in out:
                tok = _alloc("custom", term, "敏感词")
                out = out.replace(term, tok)

        # 2. API keys / secrets
        if rules.get("api_key", True):
            out = RE_API_KEY.sub(lambda m: _alloc("api_key", m.group(0), "密钥"), out)

        # 3. Chinese 18-digit Resident ID
        if rules.get("id_card", True):
            out = RE_ID_CARD.sub(lambda m: _alloc("id_card", m.group(0), "证件号"), out)

        # 4. Mobile phone
        if rules.get("phone", True):
            out = RE_PHONE.sub(lambda m: _alloc("phone", m.group(0), "手机号"), out)

        # 5. Email
        if rules.get("email", True):
            out = RE_EMAIL.sub(lambda m: _alloc("email", m.group(0), "邮箱"), out)

        # 6. Medical Record Number / Inpatient ID
        if rules.get("mrn", True):
            out = RE_MRN.sub(lambda m: m.group(1) + _alloc("mrn", m.group(2), "病历号"), out)

        # 7. Patient / Clinician names in clinical context
        if rules.get("patient_name", True):
            def _sub_name(m: re.Match) -> str:
                prefix, candidate = m.group(1), m.group(2)
                if candidate in NON_NAME_CLINICAL_WORDS or any(candidate.startswith(w) for w in ("无", "有", "未", "不", "因", "于", "已")):
                    return m.group(0)
                return prefix + _alloc("patient_name", candidate, "患者", alpha=True)

            out = RE_PATIENT_NAME.sub(_sub_name, out)

        return out, rev, hit_counts

    @staticmethod
    def restore_text(text: str, reverse_map: Dict[str, str]) -> Tuple[str, int]:
        if not text or not reverse_map:
            return text, 0
        out = str(text)
        restored = 0
        # Longest placeholder first
        for token in sorted(reverse_map.keys(), key=len, reverse=True):
            if token in out:
                count = out.count(token)
                out = out.replace(token, reverse_map[token])
                restored += count
        return out, restored

    def record_protection(self, total_hits: int) -> None:
        if total_hits <= 0:
            return
        stats = self._config.setdefault("stats", {"total_redactions": 0, "turns_protected": 0})
        stats["total_redactions"] = int(stats.get("total_redactions") or 0) + int(total_hits)
        stats["turns_protected"] = int(stats.get("turns_protected") or 0) + 1
        self._save_config()

    def preview(self, sample_text: str) -> Dict[str, Any]:
        redacted, rev_map, counts = self.redact_text(sample_text)
        restored, restored_count = self.restore_text(redacted, rev_map)
        return {
            "redacted": redacted,
            "restored": restored,
            "placeholders": list(rev_map.keys()),
            "counts": counts,
            "total_redacted": sum(counts.values()),
            "restored_count": restored_count,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled(),
            "auto_restore": bool(self._config.get("auto_restore", True)),
            "rules": dict(self._config.get("rules") or {}),
            "custom_terms": list(self._config.get("custom_terms") or []),
            "stats": dict(self._config.get("stats") or {"total_redactions": 0, "turns_protected": 0}),
        }
