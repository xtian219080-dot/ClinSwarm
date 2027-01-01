#!/usr/bin/env python3
"""Standalone CLI script to export MLX Pacemaker DPO preference pairs (`data/pacemaker_dpo_pairs.jsonl`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel.pacemaker_rl import export_pacemaker_dpo_pairs, preview_pacemaker_rule_update


def main() -> None:
    res = export_pacemaker_dpo_pairs()
    preview = preview_pacemaker_rule_update()
    print(
        json.dumps(
            {
                "exported_pairs": res["exported"],
                "total_episodes": res["total_episodes"],
                "output_path": res["path"],
                "rule_change_preview": preview["summary_lines"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
