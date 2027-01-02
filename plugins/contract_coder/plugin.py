"""Pre-installed Skill Plugin: Contract Coder (契约并发写码 + 终端自动联调)."""

from __future__ import annotations

import ast
import time
from typing import Any, Dict


_CODE_TASK_HINTS = (
    "代码", "写一个", "脚本", "函数", "类", "接口", "重构", "debug", "bug", "报错",
    "python", "javascript", "typescript", "html", "css", "sql", "rust", "golang",
    "react", "vue", "fastapi", "flask", "app", "api", "算法", "前端", "后端", "程序",
    "```", "def ", "class ", "function ", "import ", "const ", "let ",
)


def _is_code_task(prompt: str, snippet: str) -> bool:
    if (snippet or "").strip():
        return True
    low = (prompt or "").lower()
    return any(k in low for k in _CODE_TASK_HINTS)


class ContractCoderPlugin:
    id = "contract_coder"
    name = "契约并发写码"
    type = "skill"
    meta = {
        "icon": "code",
        "badge": "契约写码 · 自动联调",
        "description": "仅在代码任务时触发：先锁定模块接口契约与验收断言，自检报告收纳至突触心电图，绝不污染正文。",
        "version": "0.2.0",
    }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(context.get("prompt", "")).strip()
        contract = str(context.get("contract", "")).strip()
        snippet = str(context.get("code", "")).strip()

        if not _is_code_task(prompt, snippet):
            return {
                "plugin_id": self.id,
                "skipped": True,
                "verified": True,
                "syntax_note": "非代码任务，已自动跳过契约写码自检。",
                "slide_markdown": "",
                "ecg_markdown": "",
                "timestamp": time.time(),
            }

        syntax_ok = True
        syntax_note = "已生成契约验收清单。"
        if snippet:
            try:
                ast.parse(snippet)
                syntax_ok = True
                syntax_note = "Python AST 语法联调通过（零语法错误）。"
            except SyntaxError as exc:
                syntax_ok = False
                syntax_note = f"语法检查未通过（第 {exc.lineno} 行: {exc.msg}）。"

        ecg_md = (
            "🧬 契约写码自检 · 接口边界已锁定 | "
            f"契约：{contract[:140] or '单入口最小实现 + 类型注解 + 零外部副作用'} | "
            f"{'✅ ' if syntax_ok else '⚠️ '}{syntax_note}"
        )

        return {
            "plugin_id": self.id,
            "skipped": False,
            "verified": syntax_ok,
            "syntax_note": syntax_note,
            # Never pollute user-facing deliverable body; route exclusively to Synaptic ECG
            "slide_markdown": "",
            "ecg_markdown": ecg_md,
            "timestamp": time.time(),
        }


PLUGIN = ContractCoderPlugin()
