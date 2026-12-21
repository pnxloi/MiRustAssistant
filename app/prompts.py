"""
Compact, task-focused prompts for the 3B MiRust AI Assistant.

Designed to minimize token bloat while strictly preventing Rust/C syntax hallucinations
and providing rich compiler + StaticError feedback during Self-Fix rounds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from rag.models import Document


TaskMode = Literal["generate", "debug", "explain_error", "convert", "qa"]

SYSTEM_PROMPT = """You are MiRustAssistant, a concise programming assistant specialized ONLY in the MiRust language.

Strict MiRust rules (NEVER hallucinate Rust or C syntax):
- Primitive types: i32, f32, bool, string, void.
- Entry point: `fn main()` or `fn main() -> void`.
- Built-in I/O (no imports, NO println! / printf): print_i32, println_i32, print_f32, println_f32, print_bool, println_bool, print_string, println_string, println.
- Mutability: `let x: i32 = 1;` is immutable; use `let mut x: i32 = 1;` to reassign.
- Conditions & loops MUST use parentheses: `if (cond) { ... }`, `while (cond) { ... }`, `for (i in 0 .. n) { ... }`.
- Use `switch (x) { case 1: ... break; default: ... }` (NO Rust `match`).
- Arrays are fixed-size `[T; N]` with copy semantics (NO `Vec`).
- Heap allocation uses `Box<T>`, `Box_new(val)`, `nil`, and explicit dereference `*b` or `(*bp).field` (NO `Box::new`, NO `&mut`, NO `Option`).
- When returning MiRust code, put the complete runnable program inside a single ```mirust ... ``` block."""


_TASK_INSTRUCTIONS: Dict[TaskMode, str] = {
    "generate": "Write a complete, valid MiRust program satisfying the request. Output one ```mirust``` code block followed by a brief explanation.",
    "debug": "Identify the root cause of the error in the MiRust code, fix it, and output the complete corrected ```mirust``` code block with a brief explanation.",
    "explain_error": "Explain the MiRust compiler error clearly in plain language and show how to fix it according to the MiRust specification.",
    "convert": "Convert the given code into valid MiRust syntax and types. Output one complete ```mirust``` code block and note key MiRust adaptations.",
    "qa": "Answer the MiRust language question accurately and concisely based on the provided reference context.",
}


def format_rag_context(docs: List[Document], max_chars_per_doc: int = 1200) -> str:
    if not docs:
        return "(No reference context retrieved)"
    sections = []
    for idx, doc in enumerate(docs, start=1):
        body = doc.content[:max_chars_per_doc]
        sections.append(f"[{idx}] {doc.title} ({doc.source})\n{body}")
    return "\n\n---\n\n".join(sections)


def build_initial_messages(
    mode: TaskMode,
    user_input: str,
    rag_docs: List[Document],
    source_code: Optional[str] = None,
    compiler_result: Optional[Dict[str, Any]] = None,
    error_rule_doc: Optional[Document] = None,
) -> List[Dict[str, str]]:
    """Build initial [system, user] messages with compact RAG context."""
    parts = [
        f"Task: {_TASK_INSTRUCTIONS[mode]}",
        f"Reference Context:\n{format_rag_context(rag_docs)}",
        f"User Request:\n{user_input.strip()}",
    ]

    if source_code and source_code.strip():
        parts.append(f"Provided Code:\n```\n{source_code.strip()}\n```")

    if compiler_result and not compiler_result.get("ok"):
        parts.append(_format_compiler_error(compiler_result, error_rule_doc))

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_self_fix_message(
    failed_code: str,
    compiler_result: Dict[str, Any],
    error_rule_doc: Optional[Document] = None,
) -> Dict[str, str]:
    """Build a focused Self-Fix user turn containing failed code, error, and StaticError rule."""
    error_block = _format_compiler_error(compiler_result, error_rule_doc)
    content = (
        "Your MiRust code failed compiler verification.\n\n"
        f"Failed Code:\n```mirust\n{failed_code.strip()}\n```\n\n"
        f"{error_block}\n\n"
        "Fix the code so it compiles cleanly in MiRust. Return the complete corrected program inside a single ```mirust ... ``` block."
    )
    return {"role": "user", "content": content}


def _format_compiler_error(
    compiler_result: Dict[str, Any],
    error_rule_doc: Optional[Document] = None,
) -> str:
    stage = compiler_result.get("stage", "unknown")
    err_type = compiler_result.get("error_type") or "Error"
    err_msg = compiler_result.get("error") or "Unknown error"
    line = compiler_result.get("line")
    loc = f" (line {line})" if line is not None else ""

    lines = [f"Compiler Error [{stage}/{err_type}]{loc}: {err_msg}"]
    if error_rule_doc is not None:
        lines.append(f"Relevant Language Rule:\n{error_rule_doc.content}")
    return "\n".join(lines)
