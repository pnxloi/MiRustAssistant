"""
Pass@1 evaluation helper for comparing Base vs Fine-tuned Qwen2.5-Coder-3B on val.jsonl.

Checks first-try compilation success rate using the real MiRust compiler (`check_code`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

from app.compiler_bridge import check_code
from app.orchestrator import extract_mirust_code


def load_code_eval_samples(val_jsonl: Path) -> List[Dict[str, Any]]:
    """Load `generate` and `debug` samples from val.jsonl for Pass@1 evaluation."""
    samples: List[Dict[str, Any]] = []
    for line in val_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("task") in {"generate", "debug", "convert"}:
            samples.append(item)
    return samples


def evaluate_pass_at_1(
    val_jsonl: Path,
    generate_fn: Callable[[List[Dict[str, str]]], str],
) -> Dict[str, Any]:
    """
    Run `generate_fn(messages[:2])` on every code sample in `val_jsonl`,
    extract MiRust code, and verify with `check_code()`.
    """
    samples = load_code_eval_samples(val_jsonl)
    passed = 0
    stage_counts: Dict[str, int] = {}

    for item in samples:
        prompt_messages = item["messages"][:2]  # [system, user]
        output = generate_fn(prompt_messages)
        code = extract_mirust_code(output)
        if not code:
            stage = "no_code_block"
        else:
            res = check_code(code)
            stage = res["stage"]
            if res["ok"]:
                passed += 1
        stage_counts[stage] = stage_counts.get(stage, 0) + 1

    total = len(samples)
    pass_rate = (passed / total * 100.0) if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "pass_at_1_pct": round(pass_rate, 2),
        "stages": stage_counts,
    }
