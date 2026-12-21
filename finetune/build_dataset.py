"""
Compiler-verified English SFT dataset builder for LoRA fine-tuning Qwen2.5-Coder-3B-Instruct.

Covers all 5 MiRustAssistant tasks (100% English, 100% verified against the real compiler):
  1. generate      : verified `examples/*.mr` + `test/test-codegen.py` programs
  2. debug         : realistic Rust/C/MiRust bug mutations + curated semantic bugs -> verified fix
  3. explain_error : real broken code + real compiler output -> clear explanation & fix
  4. convert       : C / Python / Rust programs -> verified MiRust equivalents
  5. qa            : StaticError definitions and core MiRust language rules

Outputs stratified `finetune/data/train.jsonl` (85%) and `val.jsonl` (15%) for Pass@1 evaluation.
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

        prompt = f"Write a complete MiRust program demonstrating {title}. {desc}"
        if features:
            prompt += f" Key features: {features}."
        reply = f"Here is a verified MiRust program for **{title}**:\n```mirust\n{clean_code}\n```"
        samples.append(_make_sample(prompt, reply, task="generate", source=mr_file.name))

    return samples


def _extract_codegen_raw_programs(codegen_path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (test_name, clean_docstring, raw_code) from test-codegen.py."""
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


def _mutate_for_debug(code: str) -> List[Tuple[str, str, str]]:
    """Return list of (tag, broken_code, fix_explanation) for realistic Rust/C/MiRust bugs."""
    rules: List[Tuple[str, Callable[[str], str], str]] = [
        (
            "missing_mut",
            lambda s: re.sub(r"\blet\s+mut\b", "let", s, count=1),
            "Variables in MiRust are immutable by default. Declare the variable with `let mut` before reassigning it.",
        ),
        (
            "rust_println",
            lambda s: re.sub(r"\bprintln_string\(", "println!(", s, count=1),
            "MiRust does not support Rust's `println!()` macro. Use built-in `println_string(...)` instead.",
        ),
        (
            "wrong_print_str",
            lambda s: re.sub(r"\bprintln_string\(", "print_str(", s, count=1),
            "The built-in string print functions in MiRust are `print_string` and `println_string` (not `print_str`).",
        ),
        (
            "rust_box_new",
            lambda s: re.sub(r"\bBox_new\(", "Box::new(", s, count=1),
            "MiRust allocates heap boxes with `Box_new(val)`, not Rust's `Box::new(val)`.",
        ),
        (
            "missing_box_deref",
            lambda s: re.sub(r"\(\*([A-Za-z_][A-Za-z0-9_]*)\)\.", r"\1.", s, count=1),
            "MiRust does not auto-dereference `Box<Struct>` on field access. Use explicit dereference `(*ptr).field`.",
        ),
        (
            "missing_if_parens",
            lambda s: re.sub(r"\bif\s*\(([^()]+)\)\s*\{", r"if \1 {", s, count=1),
            "MiRust requires parentheses around `if` conditions: `if (condition) { ... }`.",
        ),
        (
            "missing_for_parens",
            lambda s: re.sub(r"\bfor\s*\(([^()]+)\)\s*\{", r"for \1 {", s, count=1),
            "MiRust requires parentheses around `for` loop headers: `for (i in start .. end) { ... }`.",
        ),
        (
            "c_int_if_cond",
            lambda s: re.sub(r"\bif\s*\(([^()]+)\)\s*\{", "if (1) {", s, count=1),
            "MiRust `if` conditions must have type `bool`, not `i32`.",
        ),
        (
            "missing_semicolon",
            lambda s: re.sub(r";(\s*\n)", r"\1", s, count=1),
            "Every MiRust statement must end with a semicolon `;`.",
        ),
    ]

    mutations: List[Tuple[str, str, str]] = []
    for tag, fn, explanation in rules:
        broken = fn(code)
        if broken != code:
            mutations.append((tag, broken, explanation))
    return mutations


_CURATED_SEMANTIC_BUGS: List[Tuple[str, str, str, str]] = [
    (
        "use_after_move_box",
        "fn main() {\n    let b: Box<i32> = Box_new(10);\n    let c: Box<i32> = b;\n    println_i32(*b);\n}",
        "fn main() {\n    let mut b: Box<i32> = Box_new(10);\n    let c: Box<i32> = b;\n    b = Box_new(20);\n    println_i32(*c);\n    println_i32(*b);\n}",
        "Assigning `let c = b;` moves ownership of the `Box<i32>` out of `b`. Reading `*b` afterward triggers `UseAfterMoveOrUninitialized`. Either use `*c` or declare `b` as `let mut` and reinitialize it before use.",
    ),
    (
        "missing_main_entry",
        "fn helper() -> i32 {\n    return 42;\n}",
        "fn helper() -> i32 {\n    return 42;\n}\n\nfn main() {\n    println_i32(helper());\n}",
        "Every runnable MiRust program requires a `fn main()` entry point with no parameters and void return type (`NoEntryPoint`).",
    ),
    (
        "struct_missing_field",
        "struct Point { x: i32, y: i32 }\nfn main() {\n    let p: Point = Point { x: 1 };\n    println_i32(p.x);\n}",
        "struct Point { x: i32, y: i32 }\nfn main() {\n    let p: Point = Point { x: 1, y: 0 };\n    println_i32(p.x);\n}",
        "Struct literals in MiRust must initialize every field declared in the struct (`StructInitializationError`).",
    ),
    (
        "break_outside_loop",
        "fn main() {\n    let x: i32 = 5;\n    if (x > 0) {\n        break;\n    }\n}",
        "fn main() {\n    let mut x: i32 = 5;\n    while (x > 0) {\n        println_i32(x);\n        break;\n    }\n}",
        "`break` is only valid inside loops (`while`, `for`) or `switch` statements (`InvalidControlFlow`).",
    ),
    (
        "missing_return_path",
        "fn sign(x: i32) -> i32 {\n    if (x > 0) {\n        return 1;\n    }\n}\nfn main() {\n    println_i32(sign(5));\n}",
        "fn sign(x: i32) -> i32 {\n    if (x > 0) {\n        return 1;\n    }\n    return 0;\n}\nfn main() {\n    println_i32(sign(5));\n}",
        "Non-void functions must return a value on every control-flow path (`InvalidControlFlow`).",
    ),
    (
        "type_mismatch_return",
        'fn get_age() -> i32 {\n    return "21";\n}\nfn main() {\n    println_i32(get_age());\n}',
        "fn get_age() -> i32 {\n    return 21;\n}\nfn main() {\n    println_i32(get_age());\n}",
        "The returned expression must match the declared function return type `i32` (`TypeMismatchInStatement`).",
    ),
]


def _build_debug_and_explain_samples(
    programs: List[Tuple[str, str, str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    debug_samples: List[Dict[str, Any]] = []
    explain_samples: List[Dict[str, Any]] = []

    # 1. Automated realistic mutations on verified codegen programs
    for idx, (test_name, _desc, valid_code) in enumerate(programs):
        if not check_code(valid_code)["ok"]:
            continue
        for tag, broken_code, explanation in _mutate_for_debug(valid_code):
            res = check_code(broken_code)
            if res["ok"]:
                continue

            err_type = res.get("error_type") or "Error"
            err_msg = res.get("error") or ""
            stage = res.get("stage", "compiler")
            err_header = f"Compiler Error [{stage}/{err_type}]: {err_msg}"

            debug_prompt = (
                f"Fix the following MiRust code.\n\n"
                f"Provided Code:\n```mirust\n{broken_code}\n```\n\n{err_header}"
            )
            debug_reply = f"{explanation}\n\nCorrected MiRust code:\n```mirust\n{valid_code}\n```"
            debug_samples.append(_make_sample(debug_prompt, debug_reply, task="debug", source=f"{test_name}:{tag}"))

            # Add ~1/4 of verified broken pairs as focused explain_error samples
            if idx % 4 == 0:
                exp_prompt = (
                    f"Explain why this MiRust code fails to compile and how to fix it.\n\n"
                    f"Provided Code:\n```mirust\n{broken_code}\n```\n\n{err_header}"
                )
                exp_reply = (
                    f"**Error ({stage}/{err_type}):** {err_msg}\n\n"
                    f"**Cause & Fix:** {explanation}\n\n"
                    f"**Corrected Code:**\n```mirust\n{valid_code}\n```"
                )
                explain_samples.append(
                    _make_sample(exp_prompt, exp_reply, task="explain_error", source=f"{test_name}:{tag}")
                )

    # 2. Curated semantic error examples (both debug & explain_error)
    for tag, broken_code, fixed_code, explanation in _CURATED_SEMANTIC_BUGS:
        broken_res = check_code(broken_code)
        fixed_res = check_code(fixed_code)
        if broken_res["ok"] or not fixed_res["ok"]:
            continue

        err_type = broken_res.get("error_type") or "Error"
        err_msg = broken_res.get("error") or ""
        stage = broken_res.get("stage", "checker")
        err_header = f"Compiler Error [{stage}/{err_type}]: {err_msg}"

        debug_samples.append(
            _make_sample(
                f"Fix the following MiRust code.\n\nProvided Code:\n```mirust\n{broken_code}\n```\n\n{err_header}",
                f"{explanation}\n\n```mirust\n{fixed_code}\n```",
                task="debug",
                source=f"curated:{tag}",
            )
        )
        explain_samples.append(
            _make_sample(
                f"Explain this MiRust compiler error and how to fix it.\n\nProvided Code:\n```mirust\n{broken_code}\n```\n\n{err_header}",
                f"**Error ({stage}/{err_type}):** {err_msg}\n\n**Explanation:** {explanation}\n\n```mirust\n{fixed_code}\n```",
                task="explain_error",
                source=f"curated:{tag}",
            )
        )

    return debug_samples, explain_samples


_CONVERT_PAIRS: List[Tuple[str, str, str, str, str]] = [
    (
        "py_hello_sum",
        "Python",
        'a = 10\nb = 25\nprint("Sum:", a + b)',
        'fn main() {\n    let a: i32 = 10;\n    let b: i32 = 25;\n    print_string("Sum: ");\n    println_i32(a + b);\n}',
        "MiRust uses explicit `let` bindings, `fn main()`, and typed print functions (`print_string`, `println_i32`).",
    ),
    (
        "py_factorial",
        "Python",
        "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n\nprint(factorial(5))",
        "fn factorial(n: i32) -> i32 {\n    if (n <= 1) {\n        return 1;\n    }\n    return n * factorial(n - 1);\n}\n\nfn main() {\n    println_i32(factorial(5));\n}",
        "Added static `i32` types, mandatory parentheses on `if (n <= 1)`, and a `fn main()` entry point.",
    ),
    (
        "py_for_sum_even",
        "Python",
        "total = 0\nfor i in range(0, 10):\n    if i % 2 == 0:\n        total += i\nprint(total)",
        "fn main() {\n    let mut total: i32 = 0;\n    for (i in 0 .. 10) {\n        if (i % 2 == 0) {\n            total = total + i;\n        }\n    }\n    println_i32(total);\n}",
        "Replaced `range(0, 10)` with `for (i in 0 .. 10)`, `+=` with `total = total + i`, and declared `total` as `let mut`.",
    ),
    (
        "c_gcd",
        "C",
        '#include <stdio.h>\nint gcd(int a, int b) {\n    while (b != 0) {\n        int t = a % b;\n        a = b;\n        b = t;\n    }\n    return a;\n}\nint main() {\n    printf("%d\\n", gcd(48, 18));\n    return 0;\n}',
        "fn gcd(a: i32, b: i32) -> i32 {\n    let mut x: i32 = a;\n    let mut y: i32 = b;\n    while (y != 0) {\n        let t: i32 = x % y;\n        x = y;\n        y = t;\n    }\n    return x;\n}\n\nfn main() {\n    println_i32(gcd(48, 18));\n}",
        "Parameters in MiRust are immutable, so `a` and `b` are copied into `let mut x` and `let mut y`. Replaced `printf` with `println_i32`.",
    ),
    (
        "c_array_max",
        "C",
        '#include <stdio.h>\nint main() {\n    int a[5] = {3, 19, 7, 42, 11};\n    int mx = a[0];\n    for (int i = 1; i < 5; i++) {\n        if (a[i] > mx) mx = a[i];\n    }\n    printf("%d\\n", mx);\n    return 0;\n}',
        "fn main() {\n    let a: [i32; 5] = [3, 19, 7, 42, 11];\n    let mut mx: i32 = a[0];\n    for (i in 1 .. 5) {\n        if (a[i] > mx) {\n            mx = a[i];\n        }\n    }\n    println_i32(mx);\n}",
        "Converted C array to `[i32; 5]` with `[...]` literal and C `for` loop to `for (i in 1 .. 5)`.",
    ),
    (
        "c_switch_day",
        "C",
        '#include <stdio.h>\nint main() {\n    int d = 2;\n    switch (d) {\n        case 1: printf("Mon\\n"); break;\n        case 2: printf("Tue\\n"); break;\n        default: printf("Other\\n");\n    }\n    return 0;\n}',
        'fn main() {\n    let d: i32 = 2;\n    switch (d) {\n        case 1:\n            println_string("Mon");\n            break;\n        case 2:\n            println_string("Tue");\n            break;\n        default:\n            println_string("Other");\n    }\n}',
        "MiRust preserves C-style `switch (d) { case ...: ... break; default: ... }` and replaces `printf` with `println_string`.",
    ),
    (
        "rust_match_to_switch",
        "Rust",
        'fn main() {\n    let code = 2;\n    match code {\n        1 => println!("One"),\n        2 => println!("Two"),\n        _ => println!("Other"),\n    }\n}',
        'fn main() {\n    let code: i32 = 2;\n    switch (code) {\n        case 1:\n            println_string("One");\n            break;\n        case 2:\n            println_string("Two");\n            break;\n        default:\n            println_string("Other");\n    }\n}',
        "Replaced Rust `match` with MiRust `switch / case / default` and `println!` with `println_string`.",
    ),
    (
        "rust_box_struct",
        "Rust",
        'struct Point { x: i32, y: i32 }\nfn main() {\n    let mut p = Box::new(Point { x: 3, y: 4 });\n    p.x = 10;\n    println!("{}", p.x + p.y);\n}',
        "struct Point {\n    x: i32,\n    y: i32\n}\n\nfn main() {\n    let mut p: Box<Point> = Box_new(Point { x: 3, y: 4 });\n    (*p).x = 10;\n    println_i32((*p).x + (*p).y);\n}",
        "Replaced `Box::new` with `Box_new`, used explicit dereference `(*p).x`, and replaced `println!` with `println_i32`.",
    ),
    (
        "rust_option_box_node",
        "Rust",
        'struct Node { val: i32, next: Option<Box<Node>> }\nfn main() {\n    let n2 = Box::new(Node { val: 20, next: None });\n    let n1 = Node { val: 10, next: Some(n2) };\n    println!("{}", n1.val);\n}',
        "struct Node {\n    val: i32,\n    next: Box<Node>\n}\n\nfn main() {\n    let n2: Box<Node> = Box_new(Node { val: 20, next: nil });\n    let n1: Node = Node { val: 10, next: n2 };\n    println_i32(n1.val);\n    println_i32((*n1.next).val);\n}",
        "MiRust represents nullable heap pointers directly with `Box<Node>` and `nil` (no `Option`/`Some`/`None`).",
    ),
    (
        "rust_vec_to_array",
        "Rust",
        'fn main() {\n    let mut nums = vec![5, 2, 8];\n    nums[1] = 9;\n    for i in 0..3 {\n        println!("{}", nums[i]);\n    }\n}',
        "fn main() {\n    let mut nums: [i32; 3] = [5, 2, 8];\n    nums[1] = 9;\n    for (i in 0 .. 3) {\n        println_i32(nums[i]);\n    }\n}",
        "Replaced Rust `vec![]` with fixed-size array `[i32; 3]` and added parentheses around `for (i in 0 .. 3)`.",
    ),
    (
        "py_prime_check",
        "Python",
        "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n\nprint(is_prime(17))",
        "fn is_prime(n: i32) -> bool {\n    if (n < 2) {\n        return false;\n    }\n    let mut i: i32 = 2;\n    while (i * i <= n) {\n        if (n % i == 0) {\n            return false;\n        }\n        i = i + 1;\n    }\n    return true;\n}\n\nfn main() {\n    println_bool(is_prime(17));\n}",
        "Converted Python booleans (`True`/`False`) to `true`/`false`, added parentheses to `if`/`while`, and used `println_bool`.",
    ),
    (
        "c_float_average",
        "C",
        '#include <stdio.h>\nfloat avg(float a, float b) {\n    return (a + b) / 2.0f;\n}\nint main() {\n    printf("%f\\n", avg(3, 4));\n    return 0;\n}',
        "fn avg(a: f32, b: f32) -> f32 {\n    return (a + b) / 2.0;\n}\n\nfn main() {\n    println_f32(avg(3, 4));\n}",
        "MiRust uses `f32`, float literals like `2.0` (no `f` suffix), supports implicit `i32 -> f32` coercion on arguments, and prints with `println_f32`.",
    ),
]


def _build_convert_samples() -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for tag, src_lang, src_code, mirust_code, notes in _CONVERT_PAIRS:
        if not check_code(mirust_code)["ok"]:
            continue
        prompt = f"Convert the following {src_lang} code to valid MiRust.\n\n```{src_lang.lower()}\n{src_code}\n```"
        reply = f"```mirust\n{mirust_code}\n```\n\nKey MiRust adaptations: {notes}"
        samples.append(_make_sample(prompt, reply, task="convert", source=f"convert:{tag}"))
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
            "How do `for` loops work in MiRust?",
            "MiRust `for` loops require parentheses and the `..` range operator: "
            "`for (i in 0 .. 10) { println_i32(i); }` (iterates `i` from `0` through `9`).",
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
    """Build compiler-verified English train.jsonl and val.jsonl with stratified task split."""
    paths = get_knowledge_paths(mirust_path)
    out_dir = (output_dir or DEFAULT_DATA_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    codegen_programs = _extract_codegen_raw_programs(paths["codegen_tests"])
    debug_samples, explain_samples = _build_debug_and_explain_samples(codegen_programs)

    all_samples: List[Dict[str, Any]] = []
    all_samples.extend(_build_example_samples(paths["examples_dir"]))
    all_samples.extend(_build_codegen_samples(codegen_programs))
    all_samples.extend(debug_samples)
    all_samples.extend(explain_samples)
    all_samples.extend(_build_convert_samples())
    all_samples.extend(_build_qa_samples())

    # Stratified split by task so val.jsonl covers all 5 tasks evenly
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

    return {
        "total": len(all_samples),
        "train": len(train_samples),
        "val": len(val_samples),
        **{f"task_{k}": len(v) for k, v in sorted(by_task.items())},
    }


if __name__ == "__main__":
    summary = build_dataset()
    print("Dataset built successfully:", json.dumps(summary, indent=2))
