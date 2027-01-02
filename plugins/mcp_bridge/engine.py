"""MCP (Model Context Protocol) Universal Bridge Engine for Kanade (#7).

Supports standard JSON-RPC 2.0 MCP servers over:
- `http`: Streamable HTTP / JSON-RPC endpoint
- `stdio`: Local command subprocess (e.g. `npx`, `uvx`, `python3`)

Includes server registry, live `tools/list` discovery, policy-guarded `tools/call`
(`require_approval` | `auto_read_only` | `auto_all`), and audit logging.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.mcp_bridge")

CONFIG_PATH = DATA_DIR / "mcp_servers.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "approval_policy": "require_approval",  # "require_approval" | "auto_read_only" | "auto_all"
    "timeout_sec": 15.0,
    "servers": [],
    "audit_log": [],
}

READ_ONLY_TOOL_HINTS = re.compile(
    r"^(get|list|read|search|query|find|fetch|describe|inspect|show|status|ping|lookup|view)[_-]?",
    re.IGNORECASE,
)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip().lower()).strip("_")
    return s[:40] or f"mcp_{int(time.time())}"


def _is_read_only_tool(tool_name: str) -> bool:
    return bool(READ_ONLY_TOOL_HINTS.search(str(tool_name or "").strip()))


class MCPBridgeEngine:
    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or CONFIG_PATH
        self._config: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            if self.config_path.exists():
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
        except Exception as exc:
            logger.warning("Failed to load mcp_servers.json: %s", exc)
        if not isinstance(cfg.get("servers"), list):
            cfg["servers"] = []
        if not isinstance(cfg.get("audit_log"), list):
            cfg["audit_log"] = []
        return cfg

    def _save(self) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self._config["audit_log"] = self._config.get("audit_log", [])[:40]
            self.config_path.write_text(
                json.dumps(self._config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save mcp_servers.json: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._config.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._config["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            return self.get_status()
        if "enabled" in updates:
            self._config["enabled"] = bool(updates["enabled"])
        if updates.get("approval_policy") in ("require_approval", "auto_read_only", "auto_all"):
            self._config["approval_policy"] = str(updates["approval_policy"])
        if "timeout_sec" in updates:
            self._config["timeout_sec"] = max(3.0, min(60.0, float(updates["timeout_sec"])))
        self._save()
        return self.get_status()

    def _find_server(self, server_id: str) -> Optional[Dict[str, Any]]:
        for srv in self._config.get("servers", []):
            if str(srv.get("id")) == str(server_id):
                return srv
        return None

    def upsert_server(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("MCP 服务名称不能为空")
        transport = str(payload.get("transport") or "http").strip().lower()
        if transport not in ("http", "stdio"):
            raise ValueError("transport 仅支持 http 或 stdio")
        sid = str(payload.get("id") or _slugify(name)).strip()

        url = str(payload.get("url") or "").strip()
        command = str(payload.get("command") or "").strip()
        args = [str(a) for a in (payload.get("args") or []) if str(a).strip()]
        headers = payload.get("headers") if isinstance(payload.get("headers"), dict) else {}
        env = payload.get("env") if isinstance(payload.get("env"), dict) else {}

        if transport == "http" and not url:
            raise ValueError("HTTP MCP 服务必须填写 url")
        if transport == "stdio" and not command:
            raise ValueError("stdio MCP 服务必须填写 command")

        existing = self._find_server(sid)
        entry = existing if existing is not None else {"id": sid, "cached_tools": [], "last_status": "idle", "last_error": ""}
        entry.update(
            {
                "name": name,
                "transport": transport,
                "url": url,
                "headers": {str(k): str(v) for k, v in headers.items()},
                "command": command,
                "args": args,
                "env": {str(k): str(v) for k, v in env.items()},
                "enabled": bool(payload.get("enabled", True)),
            }
        )
        if existing is None:
            self._config["servers"].append(entry)
        self._save()
        return dict(entry)

    def delete_server(self, server_id: str) -> bool:
        before = len(self._config.get("servers", []))
        self._config["servers"] = [
            s for s in self._config.get("servers", []) if str(s.get("id")) != str(server_id)
        ]
        changed = len(self._config["servers"]) < before
        if changed:
            self._save()
        return changed

    def toggle_server(self, server_id: str, enabled: bool) -> Dict[str, Any]:
        srv = self._find_server(server_id)
        if not srv:
            raise KeyError(f"未找到 MCP 服务: {server_id}")
        srv["enabled"] = bool(enabled)
        self._save()
        return dict(srv)

    async def _rpc_http(
        self,
        server: Dict[str, Any],
        method: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = str(server.get("url") or "").strip()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(server.get("headers") or {}),
        }
        timeout = float(self._config.get("timeout_sec") or 15.0)
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000,
            "method": method,
            "params": params or {},
        }
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in ctype:
                # Parse last JSON-RPC data line from SSE stream
                data_obj: Dict[str, Any] = {}
                for line in resp.text.splitlines():
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk and chunk != "[DONE]":
                            try:
                                data_obj = json.loads(chunk)
                            except Exception:
                                pass
                data = data_obj
            else:
                data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            raise RuntimeError(f"MCP RPC error: {err.get('message') if isinstance(err, dict) else err}")
        return data.get("result") if isinstance(data, dict) else {}

    async def _rpc_stdio(
        self,
        server: Dict[str, Any],
        method: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cmd = str(server.get("command") or "").strip()
        args = [str(a) for a in (server.get("args") or [])]
        timeout = float(self._config.get("timeout_sec") or 15.0)
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (server.get("env") or {}).items()})

        proc = await asyncio.create_subprocess_exec(
            cmd,
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "kanade-mcp-bridge", "version": "1.0.0"},
                },
            }
            notif = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
            call_req = {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}}
            wire = (
                json.dumps(init_req) + "\n"
                + json.dumps(notif) + "\n"
                + json.dumps(call_req) + "\n"
            ).encode("utf-8")

            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(wire)
            await proc.stdin.drain()
            proc.stdin.close()

            deadline = time.perf_counter() + timeout
            while time.perf_counter() < deadline:
                remaining = max(0.1, deadline - time.perf_counter())
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if isinstance(msg, dict) and msg.get("id") == 2:
                    if msg.get("error"):
                        err = msg["error"]
                        raise RuntimeError(f"MCP stdio error: {err.get('message') if isinstance(err, dict) else err}")
                    return msg.get("result") or {}
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = (await asyncio.wait_for(proc.stderr.read(400), timeout=0.5)).decode("utf-8", errors="replace")
                except Exception:
                    pass
            raise RuntimeError(f"MCP stdio 未返回 id=2 响应 {stderr_tail[:160]}")
        finally:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def discover_tools(self, server_id: str) -> Dict[str, Any]:
        srv = self._find_server(server_id)
        if not srv:
            raise KeyError(f"未找到 MCP 服务: {server_id}")
        try:
            if srv.get("transport") == "stdio":
                res = await self._rpc_stdio(srv, "tools/list", {})
            else:
                res = await self._rpc_http(srv, "tools/list", {})
            tools = []
            for t in (res.get("tools") or []) if isinstance(res, dict) else []:
                if isinstance(t, dict) and t.get("name"):
                    tools.append(
                        {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or "")[:240],
                            "inputSchema": t.get("inputSchema") or {},
                            "read_only": _is_read_only_tool(str(t["name"])),
                        }
                    )
            srv["cached_tools"] = tools
            srv["last_status"] = "ok"
            srv["last_error"] = ""
            self._save()
            return {"ok": True, "server_id": server_id, "tools": tools}
        except Exception as exc:
            srv["last_status"] = "error"
            srv["last_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            self._save()
            return {"ok": False, "server_id": server_id, "error": srv["last_error"], "tools": srv.get("cached_tools") or []}

    async def call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        approved: bool = False,
    ) -> Dict[str, Any]:
        srv = self._find_server(server_id)
        if not srv:
            raise KeyError(f"未找到 MCP 服务: {server_id}")
        if not srv.get("enabled", True):
            return {"ok": False, "error": f"MCP 服务 `{server_id}` 当前处于停用状态"}

        policy = str(self._config.get("approval_policy") or "require_approval")
        read_only = _is_read_only_tool(tool_name)
        allowed = (
            approved
            or policy == "auto_all"
            or (policy == "auto_read_only" and read_only)
        )
        if not allowed:
            return {
                "ok": False,
                "needs_approval": True,
                "server_id": server_id,
                "tool_name": tool_name,
                "policy": policy,
                "error": f"策略 `{policy}` 要求人工确认后再调用工具 `{tool_name}`",
            }

        t0 = time.perf_counter()
        try:
            params = {"name": tool_name, "arguments": arguments or {}}
            if srv.get("transport") == "stdio":
                res = await self._rpc_stdio(srv, "tools/call", params)
            else:
                res = await self._rpc_http(srv, "tools/call", params)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            self._log_audit(server_id, tool_name, approved=True, ok=True, duration_ms=dur_ms, summary=str(res)[:160])
            return {"ok": True, "server_id": server_id, "tool_name": tool_name, "duration_ms": dur_ms, "result": res}
        except Exception as exc:
            dur_ms = int((time.perf_counter() - t0) * 1000)
            err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            self._log_audit(server_id, tool_name, approved=True, ok=False, duration_ms=dur_ms, summary=err_msg)
            return {"ok": False, "server_id": server_id, "tool_name": tool_name, "duration_ms": dur_ms, "error": err_msg}

    def _log_audit(self, server_id: str, tool_name: str, *, approved: bool, ok: bool, duration_ms: int, summary: str) -> None:
        self._config.setdefault("audit_log", []).insert(
            0,
            {
                "ts": round(time.time(), 2),
                "server_id": server_id,
                "tool_name": tool_name,
                "approved": approved,
                "ok": ok,
                "duration_ms": duration_ms,
                "summary": summary,
            },
        )
        self._save()

    def build_prompt_tool_manifest(self) -> str:
        if not self.is_enabled():
            return ""
        lines: List[str] = []
        for srv in self._config.get("servers", []):
            if not srv.get("enabled", True):
                continue
            tools = srv.get("cached_tools") or []
            if not tools:
                continue
            tool_names = ", ".join(t["name"] for t in tools[:8] if isinstance(t, dict) and t.get("name"))
            if tool_names:
                lines.append(f"- {srv['name']} (`{srv['id']}`): {tool_names}")
        if not lines:
            return ""
        return "【已挂载 MCP 外部工具清单（如需调用请在回答末尾标明建议调用的工具与参数）】\n" + "\n".join(lines)

    def get_status(self) -> Dict[str, Any]:
        servers = self._config.get("servers", [])
        enabled_servers = [s for s in servers if s.get("enabled", True)]
        total_tools = sum(len(s.get("cached_tools") or []) for s in enabled_servers)
        return {
            "enabled": self.is_enabled(),
            "approval_policy": str(self._config.get("approval_policy") or "require_approval"),
            "timeout_sec": float(self._config.get("timeout_sec") or 15.0),
            "server_count": len(servers),
            "enabled_server_count": len(enabled_servers),
            "total_tools": total_tools,
            "servers": [dict(s) for s in servers],
            "audit_log": list(self._config.get("audit_log", [])[:15]),
        }
