"""Web, PubMed, arXiv & Crossref Evidence Verifier Engine for Kanade.

Provides:
- Real-time retrieval from PubMed (NCBI E-utilities), arXiv (Atom API),
  Crossref (DOI metadata), and Web Search (Tavily if configured, else DuckDuckGo Instant API).
- Smart `auto` trigger for clinical/medical/research/citation/latest-info queries.
- Prompt evidence injection (`on_before_cloud_prompt`) + optional verified references footer
  (`on_after_final_response`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.web_pubmed_verifier")

CONFIG_PATH = DATA_DIR / "web_pubmed_verifier.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "mode": "auto",  # "off" | "auto" | "always"
    "sources": ["pubmed", "arxiv", "crossref", "web"],
    "max_results_per_source": 3,
    "timeout_sec": 8.0,
    "append_citations_footer": True,
    "tavily_api_key": "",
}

AUTO_TRIGGER_PATTERNS = re.compile(
    r"(指南|剂量|用药|治疗|诊断|临床|病例|循证|文献|论文|期刊|研究|机制|副作用|禁忌|"
    r"pubmed|arxiv|doi|rct|meta-?analysis|guideline|dosage|clinical|evidence|paper|study|"
    r"最新|近期|2025|2026|2027|联网|检索|查一下|搜一下|核验|引用|出处)",
    re.IGNORECASE,
)

BIOMED_PATTERNS = re.compile(
    r"(临床|医学|患者|病|药|剂量|指南|心电|高钾|肿瘤|手术|基因|细胞|免疫|代谢|神经|"
    r"pubmed|clinical|patient|drug|dosage|therapy|disease|cancer|cardio|guideline|trial)",
    re.IGNORECASE,
)


def _clean_query(text: str, max_len: int = 160) -> str:
    s = re.sub(r"```[\s\S]*?```", " ", str(text or ""))
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0] or s[:max_len]
    return s


def parse_arxiv_atom(xml_text: str, limit: int = 3) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not xml_text or not xml_text.strip():
        return items
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("a:entry", ns)[:limit]:
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", default="", namespaces=ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", default="", namespaces=ns) or "")).strip()
        link = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
        authors = [
            (a.findtext("a:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("a:author", ns)[:3]
        ]
        if title:
            items.append(
                {
                    "source": "arXiv",
                    "title": title,
                    "authors": ", ".join(a for a in authors if a),
                    "venue": "arXiv",
                    "date": published,
                    "url": link,
                    "snippet": summary[:240],
                }
            )
    return items


class WebPubMedVerifierEngine:
    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or CONFIG_PATH
        self._cache: Dict[str, tuple[float, List[Dict[str, Any]]]] = {}
        self._history: List[Dict[str, Any]] = []
        self._config: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        try:
            if self.config_path.exists():
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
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
            logger.warning("Failed to save web_pubmed_verifier config: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._config.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._config["enabled"] = bool(enabled)
        self._save_config()
        return self.is_enabled()

    def get_config(self) -> Dict[str, Any]:
        out = dict(self._config)
        # Mask API key for UI display
        key = str(out.get("tavily_api_key") or "")
        out["has_tavily_key"] = bool(key.strip())
        out["tavily_api_key"] = (key[:6] + "…" + key[-4:]) if len(key) > 12 else ("***" if key else "")
        return out

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            return self.get_config()
        if "enabled" in updates:
            self._config["enabled"] = bool(updates["enabled"])
        if updates.get("mode") in ("off", "auto", "always"):
            self._config["mode"] = str(updates["mode"])
        if isinstance(updates.get("sources"), list):
            valid = [s for s in updates["sources"] if s in ("pubmed", "arxiv", "crossref", "web")]
            if valid:
                self._config["sources"] = valid
        if "max_results_per_source" in updates:
            self._config["max_results_per_source"] = max(1, min(8, int(updates["max_results_per_source"])))
        if "timeout_sec" in updates:
            self._config["timeout_sec"] = max(2.0, min(20.0, float(updates["timeout_sec"])))
        if "append_citations_footer" in updates:
            self._config["append_citations_footer"] = bool(updates["append_citations_footer"])
        if "tavily_api_key" in updates and isinstance(updates["tavily_api_key"], str):
            val = updates["tavily_api_key"].strip()
            if val and not val.endswith("…") and val != "***":
                self._config["tavily_api_key"] = val
            elif val == "":
                self._config["tavily_api_key"] = ""
        self._save_config()
        return self.get_config()

    def should_trigger(self, prompt: str) -> bool:
        if not self.is_enabled():
            return False
        mode = str(self._config.get("mode") or "auto")
        if mode == "off":
            return False
        clean = str(prompt or "").strip()
        if len(clean) < 6:
            return False
        if mode == "always":
            return True
        return bool(AUTO_TRIGGER_PATTERNS.search(clean))

    async def _search_pubmed(self, client: httpx.AsyncClient, query: str, limit: int) -> List[Dict[str, Any]]:
        esearch = await client.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmax": limit, "retmode": "json", "sort": "relevance"},
        )
        esearch.raise_for_status()
        id_list = (esearch.json().get("esearchresult") or {}).get("idlist") or []
        if not id_list:
            return []
        esum = await client.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(id_list[:limit]), "retmode": "json"},
        )
        esum.raise_for_status()
        res_map = esum.json().get("result") or {}
        items: List[Dict[str, Any]] = []
        for pmid in id_list[:limit]:
            rec = res_map.get(str(pmid))
            if not isinstance(rec, dict):
                continue
            title = str(rec.get("title") or "").strip().rstrip(".")
            authors = [str(a.get("name") or "") for a in (rec.get("authors") or [])[:3] if isinstance(a, dict)]
            journal = str(rec.get("fulljournalname") or rec.get("source") or "PubMed").strip()
            pubdate = str(rec.get("pubdate") or "").strip()
            if title:
                items.append(
                    {
                        "source": "PubMed",
                        "title": title,
                        "authors": ", ".join(a for a in authors if a),
                        "venue": journal,
                        "date": pubdate,
                        "pmid": str(pmid),
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        "snippet": f"PMID: {pmid} · {journal} ({pubdate})",
                    }
                )
        return items

    async def _search_arxiv(self, client: httpx.AsyncClient, query: str, limit: int) -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote(query)
        url = f"https://export.arxiv.org/api/query?search_query=all:{encoded}&start=0&max_results={limit}"
        resp = await client.get(url)
        resp.raise_for_status()
        return parse_arxiv_atom(resp.text, limit=limit)

    async def _search_crossref(self, client: httpx.AsyncClient, query: str, limit: int) -> List[Dict[str, Any]]:
        resp = await client.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": limit, "select": "DOI,title,author,container-title,published"},
            headers={"User-Agent": "Kanade-ClinSwarm/0.4 (mailto:kanade@local.dev)"},
        )
        resp.raise_for_status()
        raw_items = (resp.json().get("message") or {}).get("items") or []
        items: List[Dict[str, Any]] = []
        for rec in raw_items[:limit]:
            if not isinstance(rec, dict):
                continue
            titles = rec.get("title") or []
            title = str(titles[0] if titles else "").strip()
            doi = str(rec.get("DOI") or "").strip()
            containers = rec.get("container-title") or []
            venue = str(containers[0] if containers else "Crossref").strip()
            parts = ((rec.get("published") or {}).get("date-parts") or [[]])[0]
            year = str(parts[0]) if parts else ""
            if title and doi:
                items.append(
                    {
                        "source": "Crossref",
                        "title": title,
                        "authors": "",
                        "venue": venue,
                        "date": year,
                        "doi": doi,
                        "url": f"https://doi.org/{doi}",
                        "snippet": f"DOI: {doi} · {venue} ({year})",
                    }
                )
        return items

    async def _search_web(self, client: httpx.AsyncClient, query: str, limit: int) -> List[Dict[str, Any]]:
        tavily_key = str(self._config.get("tavily_api_key") or "").strip()
        if tavily_key:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": query, "max_results": limit, "search_depth": "basic"},
            )
            resp.raise_for_status()
            out: List[Dict[str, Any]] = []
            for r in (resp.json().get("results") or [])[:limit]:
                if isinstance(r, dict) and r.get("title"):
                    out.append(
                        {
                            "source": "Web(Tavily)",
                            "title": str(r.get("title") or "").strip(),
                            "authors": "",
                            "venue": "Web",
                            "date": "",
                            "url": str(r.get("url") or "").strip(),
                            "snippet": str(r.get("content") or "")[:240],
                        }
                    )
            return out

        resp = await client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
        )
        resp.raise_for_status()
        data = resp.json()
        items: List[Dict[str, Any]] = []
        abstract = str(data.get("AbstractText") or "").strip()
        if abstract:
            items.append(
                {
                    "source": "Web(DDG)",
                    "title": str(data.get("Heading") or query).strip(),
                    "authors": "",
                    "venue": str(data.get("AbstractSource") or "DuckDuckGo"),
                    "date": "",
                    "url": str(data.get("AbstractURL") or "").strip(),
                    "snippet": abstract[:240],
                }
            )
        for topic in (data.get("RelatedTopics") or [])[: max(0, limit - len(items))]:
            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                items.append(
                    {
                        "source": "Web(DDG)",
                        "title": str(topic.get("Text") or "")[:90],
                        "authors": "",
                        "venue": "DuckDuckGo",
                        "date": "",
                        "url": str(topic.get("FirstURL") or ""),
                        "snippet": str(topic.get("Text") or "")[:220],
                    }
                )
        return items

    async def verify_and_retrieve(
        self,
        query: str,
        *,
        sources: Optional[List[str]] = None,
        limit_per_source: Optional[int] = None,
    ) -> Dict[str, Any]:
        q = _clean_query(query)
        if not q:
            return {"query": "", "items": [], "sources_queried": [], "cached": False}

        active_sources = list(sources or self._config.get("sources") or ["pubmed", "arxiv", "crossref", "web"])
        # Prioritize biomed sources for clinical queries, keep fast
        if sources is None and BIOMED_PATTERNS.search(q):
            active_sources = [s for s in ("pubmed", "crossref", "web", "arxiv") if s in active_sources]
        limit = int(limit_per_source or self._config.get("max_results_per_source") or 3)
        timeout = float(self._config.get("timeout_sec") or 8.0)

        cache_key = f"{q.lower()}|{','.join(active_sources)}|{limit}"
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached and (now - cached[0]) < 900:
            items = list(cached[1])
            return {
                "query": q,
                "items": items,
                "sources_queried": active_sources,
                "cached": True,
                "evidence_block": self.format_evidence_block(q, items),
                "references_markdown": self.format_references_markdown(items),
            }

        items: List[Dict[str, Any]] = []
        errors: Dict[str, str] = {}
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            tasks = []
            task_names = []
            for src in active_sources:
                if src == "pubmed":
                    tasks.append(self._search_pubmed(client, q, limit))
                    task_names.append("pubmed")
                elif src == "arxiv":
                    tasks.append(self._search_arxiv(client, q, limit))
                    task_names.append("arxiv")
                elif src == "crossref":
                    tasks.append(self._search_crossref(client, q, limit))
                    task_names.append("crossref")
                elif src == "web":
                    tasks.append(self._search_web(client, q, limit))
                    task_names.append("web")

            results = await asyncio.gather(*tasks, return_exceptions=True)
            seen_titles: set[str] = set()
            for name, res in zip(task_names, results):
                if isinstance(res, Exception):
                    errors[name] = f"{type(res).__name__}: {str(res)[:120]}"
                    continue
                for rec in (res or []):
                    tkey = str(rec.get("title") or "").strip().lower()[:80]
                    if tkey and tkey not in seen_titles:
                        seen_titles.add(tkey)
                        items.append(rec)

        self._cache[cache_key] = (now, items)
        self._history.insert(
            0,
            {
                "ts": round(now, 2),
                "query": q,
                "count": len(items),
                "sources": active_sources,
                "errors": errors,
            },
        )
        self._history = self._history[:30]

        return {
            "query": q,
            "items": items,
            "sources_queried": active_sources,
            "errors": errors,
            "cached": False,
            "evidence_block": self.format_evidence_block(q, items),
            "references_markdown": self.format_references_markdown(items),
        }

    @staticmethod
    def format_evidence_block(query: str, items: List[Dict[str, Any]]) -> str:
        if not items:
            return ""
        lines = [
            f"【已核验外部循证检索结果（共 {len(items)} 条，检索词：{query}）】",
            "请优先基于以下真实检索来源作答并在正文中标注对应编号 [1]、[2]；若某项断言无来源支持请明确说明，严禁编造 DOI 或 PMID：",
        ]
        for idx, it in enumerate(items[:8], start=1):
            src = it.get("source", "Source")
            title = it.get("title", "")
            venue = it.get("venue", "")
            date = it.get("date", "")
            url = it.get("url", "")
            snip = it.get("snippet", "")
            meta = " · ".join(x for x in (src, venue, date) if x)
            lines.append(f"[{idx}] {title} ({meta}) — {url}")
            if snip:
                lines.append(f"    摘要/标识：{snip}")
        return "\n".join(lines)

    @staticmethod
    def format_references_markdown(items: List[Dict[str, Any]]) -> str:
        if not items:
            return ""
        lines = ["\n\n---\n**🔎 循证检索参考来源（已自动核验）**"]
        for idx, it in enumerate(items[:6], start=1):
            src = it.get("source", "Source")
            title = it.get("title", "Untitled")
            date = f" ({it['date']})" if it.get("date") else ""
            url = it.get("url", "")
            if url:
                lines.append(f"{idx}. [{title}]({url}) — *{src}*{date}")
            else:
                lines.append(f"{idx}. {title} — *{src}*{date}")
        return "\n".join(lines)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled(),
            "config": self.get_config(),
            "recent_queries": self._history[:10],
            "cache_entries": len(self._cache),
        }
