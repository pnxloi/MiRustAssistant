"""
Compiler-verified SFT dataset builder for LoRA fine-tuning Qwen2.5-Coder-3B-Instruct.

Generates 4 complementary task categories from the official MiRust repository:
  1. Code generation from verified `examples/*.mr` (English + Vietnamese prompts)
  2. Code generation from verified `test/test-codegen.py` cases
  3. Debug / Self-Fix pairs (realistic Rust/C/MiRust bugs checked by the real compiler)
  4. StaticError & MiRust syntax Q&A pairs

Every single MiRust code target is verified with `check_code()` before being written.
Splits deterministically into `finetune/data/train.jsonl` (85%) and `val.jsonl` (15%).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.compiler_bridge import check_code, get_knowledge_paths
from app.prompts import SYSTEM_PROMPT
from rag.ingest import STATIC_ERROR_GUIDES


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def _make_sample(
    user_prompt: str,
    assistant_reply: str,
    task: str,
    source: str,
) -> Dict[str, Any]:
    return {
        "task": task,
        "source": source,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt.strip()},
            {"role": "assistant", "content": assistant_reply.strip()},
        ],
    }


def _strip_header_comments(code: str) -> str:
    lines = code.splitlines()
    idx = 0
    while idx < len(lines) and (lines[idx].startswith("//") or not lines[idx].strip()):
        idx += 1
    return "\n".join(lines[idx:]).strip()


def _build_example_samples(examples_dir: Path) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for mr_file in sorted(examples_dir.glob("*.mr")):
        full_code = mr_file.read_text(encoding="utf-8").strip()
        if not check_code(full_code)["ok"]:
            continue

        title_m = re.search(r"(?m)^//\s*Title:\s*(.+)$", full_code)
        desc_m = re.search(r"(?m)^//\s*Description:\s*(.+)$", full_code)
        feat_m = re.search(r"(?m)^//\s*Features:\s*(.+)$", full_code)

        title = title_m.group(1).strip() if title_m else mr_file.stem
        desc = desc_m.group(1).strip() if desc_m else title
        features = feat_m.group(1).strip() if feat_m else ""
        clean_code = _strip_header_comments(full_code)
        reply = f"Here is a verified MiRust program for **{title}**:\n```mirust\n{clean_code}\n```"

        # English prompt
        en_prompt = f"Write a complete MiRust program demonstrating {title}. {desc}"
        if features:
            en_prompt += f" Key features: {features}."
        samples.append(_make_sample(en_prompt, reply, task="generate", source=mr_file.name))

        # Vietnamese prompt
        vi_prompt = f"Viết chương trình MiRust hoàn chỉnh minh họa: {title}."
        if features:
            vi_prompt += f" Sử dụng các tính năng: {features}."
        vi_reply = f"Dưới đây là chương trình MiRust chuẩn cho **{title}**:\n```mirust\n{clean_code}\n```"
        samples.append(_make_sample(vi_prompt, vi_reply, task="generate", source=mr_file.name))

    return samples


def _extract_codegen_raw_programs(codegen_path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (test_name, docstring, raw_code) from test-codegen.py."""
    source_code = codegen_path.read_text(encoding="utf-8")
    tree = ast.parse(source_code)
    items: List[Tuple[str, str, str]] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        docstring = (ast.get_docstring(node) or "").strip()
        raw_code: Optional[str] = None
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "raw_code"
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                raw_code = stmt.value.value.strip()
        if raw_code and docstring:
            # Remove leading "Test NN: " prefix for cleaner natural prompts
            clean_doc = re.sub(r"^Test\s+\d+:\s*", "", docstring).strip()
            items.append((node.name, clean_doc, raw_code))
    return items


def _build_codegen_samples(programs: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for test_name, desc, code in programs:
        if not check_code(code)["ok"]:
            continue
        prompt = f"Write a valid MiRust program for: {desc}."
        reply = f"```mirust\n{code}\n```"
        samples.append(_make_sample(prompt, reply, task="generate", source=f"test-codegen.py::{test_name}"))
    return samples


def _mutate_for_debug(code: str) -> List[Tuple[str, str]]:
    """Apply realistic MiRust/Rust/C mistake mutations to generate verified debug pairs."""
    mutations: List[Tuple[str, str]] = []

    rules: List[Tuple[str, Callable[[str], str]]] = [
        ("missing_mut", lambda s: re.sub(r"\blet\s+mut\b", "let", s, count=1)),
        ("rust_println", lambda s: re.sub(r"\bprintln_string\(", "println!(", s, count=1)),
        ("rust_box_new", lambda s: re.sub(r"\bBox_new\(", "Box::new(", s, count=1)),
        ("missing_if_parens", lambda s: re.sub(r"\bif\s*\(([^()]+)\)\s*\{", r"if \1 {", s, count=1)),
        ("missing_for_parens", lambda s: re.sub(r"\bfor\s*\(([^()]+)\)\s*\{", r"for \1 {", s, count=1)),
        ("missing_semicolon", lambda s: re.sub(r";(\s*\n)", r"\1", s, count=1)),
    ]

    for tag, fn in rules:
        broken = fn(code)
        if broken != code:
            mutations.append((tag, broken))
    return mutations


def _build_debug_samples(programs: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen_pairs = set()

    for test_name, desc, valid_code in programs:
        if not check_code(valid_code)["ok"]:
            continue
        for tag, broken_code in _mutate_for_debug(valid_code):
            res = check_code(broken_code)
            if res["ok"]:
                continue  # Mutation did not actually break compilation
            key = (test_name, tag)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            err_type = res.get("error_type") or "Error"
            err_msg = res.get("error") or ""
            stage = res.get("stage", "compiler")
            prompt = (
                f"Fix the following MiRust code.\n\n"
                f"Provided Code:\n```mirust\n{broken_code}\n```\n\n"
                f"Compiler Error [{stage}/{err_type}]: {err_msg}"
            )
            reply = (
                f"The error `{err_type}` occurs at the `{stage}` stage ({err_msg}). "
                f"Here is the corrected MiRust code:\n```mirust\n{valid_code}\n```"
            )
            samples.append(_make_sample(prompt, reply, task="debug", source=f"{test_name}:{tag}"))
    return samples


def _build_qa_samples() -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []

    for err_name, guide in STATIC_ERROR_GUIDES.items():
        prompt = f"What does the MiRust compiler error `{err_name}` mean and how do I fix it?"
        reply = f"`{err_name}`: {guide}"
        samples.append(_make_sample(prompt, reply, task="qa", source=f"StaticError.py::{err_name}"))

    core_qa = [
        (
            "How do I print values in MiRust? Can I use `println!()`?",
            "No, MiRust does not have Rust's `println!()` macro. Use the built-in functions directly without imports: "
            "`print_i32`, `println_i32`, `print_f32`, `println_f32`, `print_bool`, `println_bool`, "
            "`print_string`, `println_string`, and `println()`.",
        ),
        (
            "How do I allocate heap memory and dereference pointers in MiRust?",
            "Use `Box<T>` with `Box_new(value)` (not `Box::new`). Use `nil` for null boxes, `*b` to dereference, "
            "and `(*bp).field` to access struct fields inside a `Box<Struct>`. Note that `Box<T>` follows move semantics.",
        ),
        (
            "Does MiRust support `match` or `Vec` like Rust?",
            "No. MiRust uses `switch (expr) { case v: ... break; default: ... }` instead of `match`, "
            "and fixed-size arrays `[T; N]` with copy semantics instead of `Vec`.",
        ),
        (
            "Cú pháp vòng lặp `for` trong MiRust viết như thế nào?",
            "Vòng lặp `for` trong MiRust bắt buộc có dấu ngoặc tròn và toán tử khoảng `..`: "
            "`for (i in 0 .. 10) { println_i32(i); }` (duyệt `i` từ `0` đến `9`).",
        ),
    ]
    for q, a in core_qa:
        samples.append(_make_sample(q, a, task="qa", source="core_rules"))
    return samples


def build_dataset(
    output_dir: Optional[Path] = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    mirust_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Build compiler-verified train.jsonl and val.jsonl with stratified task split."""
    paths = get_knowledge_paths(mirust_path)
    out_dir = (output_dir or DEFAULT_DATA_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    codegen_programs = _extract_codegen_raw_programs(paths["codegen_tests"])

    all_samples: List[Dict[str, Any]] = []
    all_samples.extend(_build_example_samples(paths["examples_dir"]))
    all_samples.extend(_build_codegen_samples(codegen_programs))
    all_samples.extend(_build_debug_samples(codegen_programs))
    all_samples.extend(_build_qa_samples())

    # Stratified split by task so val.jsonl covers generate, debug, and qa evenly
    rng = random.Random(seed)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for sample in all_samples:
        by_task.setdefault(sample["task"], []).append(sample)

    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    for task, items in sorted(by_task.items()):
        rng.shuffle(items)
        val_count = max(1, int(round(len(items) * val_ratio)))
        val_samples.extend(items[:val_count])
        train_samples.extend(items[val_count:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in train_samples) + "\n",
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in val_samples) + "\n",
        encoding="utf-8",
    )

    stats = {
        "total": len(all_samples),
        "train": len(train_samples),
        "val": len(val_samples),
        **{f"task_{k}": len(v) for k, v in sorted(by_task.items())},
    }
    return stats


if __name__ == "__main__":
    summary = build_dataset()
    print("Dataset built successfully:", json.dumps(summary, indent=2))
