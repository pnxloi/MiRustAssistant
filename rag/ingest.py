"""
Structure-aware ingestion pipeline for the MiRust RAG Knowledge Base.

Reads the 6 official sources from the MiRust repository:
  1. specification/language_spec_v1.0.pdf (chunked by section headings)
  2. src/grammar/MiRust.g4                (chunked by parser rule / lexer section)
  3. src/checker/StaticError.py           (chunked by individual error class)
  4. src/runtime/io.java                  (kept intact as Runtime API reference)
  5. examples/*.mr                        (kept intact per example file)
  6. test/test-codegen.py                 (chunked per raw-source test function)

Outputs:
  - <index_dir>/chunks.json  (structured chunks for BM25 & exact StaticError lookup)
  - <index_dir>/chroma/      (persistent ChromaDB vector store)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Dict, List, Optional

from app.compiler_bridge import get_knowledge_paths
from app.config import settings
from rag.models import Document


STATIC_ERROR_GUIDES: Dict[str, str] = {
    "TypeMismatchInStatement": (
        "Occurs when a statement has incompatible types (e.g., non-bool condition in "
        "if/while, invalid return type, assigning mismatched type to a variable/field/element, "
        "or non-i32 bounds in for-range)."
    ),
    "TypeMismatchInExpression": (
        "Occurs when an expression operator, function call argument, array literal element, "
        "indexing, field access, or dereference receives an incompatible type."
    ),
    "CannotAssignToConstant": (
        "Occurs when assigning to an immutable variable (declared with `let` instead of `let mut`), "
        "a function parameter, or a field/element/dereference of an immutable binding."
    ),
    "Undeclared": (
        "Occurs when referencing a variable, function, struct, field, or type name that has not "
        "been declared in the current or enclosing scopes."
    ),
    "Redeclared": (
        "Occurs when declaring a variable, parameter, function, struct, field, or type alias "
        "with a name that already exists in the same scope."
    ),
    "UseAfterMoveOrUninitialized": (
        "Occurs when reading a variable before it is initialized, or using a `Box<T>` variable "
        "after its ownership has been moved (assigned/passed) without reinitializing it."
    ),
    "NoEntryPoint": (
        "Occurs when the program has no valid `fn main()` entry point (must take no parameters "
        "and return void)."
    ),
    "TypeResolutionError": (
        "Occurs when a type alias or struct definition has an unresolvable or cyclic type "
        "(note: recursive structs must break cycles using `Box<T>`)."
    ),
    "InvalidControlFlow": (
        "Occurs when `break` is used outside a loop/switch, `continue` is used outside a loop, "
        "or a non-void function fails to return a value on all control-flow paths."
    ),
    "StructInitializationError": (
        "Occurs when a struct literal has missing fields, duplicate fields, unknown fields, "
        "or mismatched field value types."
    ),
    "GlobalInitializationError": (
        "Occurs when a global variable declaration lacks a valid constant/allowed initializer "
        "or violates global declaration rules."
    ),
}


def chunk_grammar(path: Path) -> List[Document]:
    """Chunk MiRust.g4 by individual parser rules and grouped lexer sections."""
    text = path.read_text(encoding="utf-8")
    docs: List[Document] = []

    parts = re.split(r"//\s*=+\s*\r?\n//\s*Lexer Rules\s*\r?\n//\s*=+", text, maxsplit=1)
    parser_part = parts[0]
    lexer_part = parts[1] if len(parts) > 1 else ""

    # Parser rules: each rule starts with lowercase identifier at line start and ends with ';'
    rule_pattern = re.compile(r"(?m)^([a-z][A-Za-z0-9_]*)\s*\r?\n\s*:.*?;", re.DOTALL)
    for match in rule_pattern.finditer(parser_part):
        rule_name = match.group(1)
        rule_body = match.group(0).strip()
        docs.append(
            Document(
                id=f"grammar_rule_{rule_name}",
                source="MiRust.g4",
                kind="grammar",
                title=f"Grammar rule: {rule_name}",
                content=f"MiRust ANTLR4 parser rule `{rule_name}`:\n```antlr\n{rule_body}\n```",
                metadata={"rule": rule_name, "section": "parser"},
            )
        )

    # Lexer sections: split by top-level `// Section` comments
    if lexer_part.strip():
        section_blocks = re.split(r"(?m)^(?=//\s*[A-Z])", lexer_part.strip())
        for idx, block in enumerate(section_blocks):
            block = block.strip()
            if not block:
                continue
            first_line = block.splitlines()[0].lstrip("/ ").strip()
            docs.append(
                Document(
                    id=f"grammar_lexer_{idx}",
                    source="MiRust.g4",
                    kind="grammar",
                    title=f"Lexer rules: {first_line}",
                    content=f"MiRust ANTLR4 lexer rules ({first_line}):\n```antlr\n{block}\n```",
                    metadata={"section": "lexer", "subsection": first_line},
                )
            )

    return docs


def chunk_static_errors(path: Path) -> List[Document]:
    """Chunk StaticError.py by individual StaticError subclass."""
    source_code = path.read_text(encoding="utf-8")
    tree = ast.parse(source_code)
    lines = source_code.splitlines()
    docs: List[Document] = []

    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name == "StaticError":
            continue
        snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
        guide = STATIC_ERROR_GUIDES.get(node.name, "Static semantic error in MiRust.")
        content = (
            f"MiRust StaticError: `{node.name}`\n"
            f"Rule: {guide}\n"
            f"Definition:\n```python\n{snippet}\n```"
        )
        docs.append(
            Document(
                id=f"static_error_{node.name}",
                source="StaticError.py",
                kind="static_error",
                title=f"StaticError: {node.name}",
                content=content,
                metadata={"error_type": node.name},
            )
        )

    return docs


def chunk_runtime_io(path: Path) -> List[Document]:
    """Keep io.java intact as a single Runtime API reference document."""
    code = path.read_text(encoding="utf-8").strip()
    content = (
        "MiRust Built-in Runtime API (io.java)\n"
        "Built-in functions available directly in MiRust without imports:\n"
        "- print_i32(i32), println_i32(i32)\n"
        "- print_f32(f32), println_f32(f32)\n"
        "- print_bool(bool), println_bool(bool)\n"
        "- print_string(string), println_string(string)\n"
        "- println()\n"
        "- Box_new(val) -> Box<T>\n\n"
        f"```java\n{code}\n```"
    )
    return [
        Document(
            id="runtime_io_api",
            source="io.java",
            kind="runtime_io",
            title="Built-in Runtime API (io.java)",
            content=content,
            metadata={"functions": "print_i32,println_i32,print_f32,println_f32,print_bool,println_bool,print_string,println_string,println,Box_new"},
        )
    ]


def chunk_examples(examples_dir: Path) -> List[Document]:
    """Keep each verified `.mr` example file intact as one self-contained chunk."""
    docs: List[Document] = []
    for mr_file in sorted(examples_dir.glob("*.mr")):
        code = mr_file.read_text(encoding="utf-8").strip()
        title_match = re.search(r"(?m)^//\s*Title:\s*(.+)$", code)
        features_match = re.search(r"(?m)^//\s*Features:\s*(.+)$", code)
        title = title_match.group(1).strip() if title_match else mr_file.stem
        features = features_match.group(1).strip() if features_match else ""

        docs.append(
            Document(
                id=f"example_{mr_file.stem}",
                source=f"examples/{mr_file.name}",
                kind="example",
                title=f"Example: {title}",
                content=f"Verified MiRust example ({mr_file.name} - {title}):\n```mirust\n{code}\n```",
                metadata={"file": mr_file.name, "features": features},
            )
        )
    return docs


def chunk_codegen_tests(path: Path) -> List[Document]:
    """Extract raw-code MiRust snippets and docstrings from test-codegen.py."""
    source_code = path.read_text(encoding="utf-8")
    tree = ast.parse(source_code)
    docs: List[Document] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        docstring = (ast.get_docstring(node) or node.name).strip()
        raw_code: Optional[str] = None
        expected: Optional[str] = None

        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target_name = stmt.targets[0].id
                if target_name == "raw_code" and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    raw_code = stmt.value.value.strip()
                elif target_name == "expected" and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    expected = stmt.value.value

        if not raw_code:
            continue

        expected_note = f"\nExpected output: `{expected}`" if expected is not None else ""
        docs.append(
            Document(
                id=f"codegen_{node.name}",
                source="test-codegen.py",
                kind="codegen_test",
                title=docstring,
                content=f"MiRust verified test ({docstring}):\n```mirust\n{raw_code}\n```{expected_note}",
                metadata={"test_name": node.name},
            )
        )
    return docs


def _split_large_section(text: str, max_chars: int = 1600) -> List[str]:
    """Split an oversized spec section cleanly along paragraph/line boundaries."""
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Fallback line-based split without breaking mid-line
            buf = ""
            for line in para.splitlines():
                if buf and len(buf) + len(line) + 1 > max_chars:
                    chunks.append(buf)
                    buf = line
                else:
                    buf = f"{buf}\n{line}".strip()
            if buf:
                chunks.append(buf)
        elif current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_spec_pdf(path: Path) -> List[Document]:
    """Extract and chunk language_spec_v1.0.pdf by numbered section headings."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
    full_text = "\n\n".join(p for p in pages_text if p)

    # Split at numbered headings such as "1 Introduction" or "4.3 Ownership and Move Semantics"
    heading_re = re.compile(r"(?m)^(?=\d+(?:\.\d+)*\s+[A-Z][^\n]{2,80}$)")
    sections = [s.strip() for s in heading_re.split(full_text) if s.strip()]

    docs: List[Document] = []
    for sec_idx, section in enumerate(sections):
        first_line = section.splitlines()[0].strip()
        sub_chunks = _split_large_section(section, max_chars=1600)
        for sub_idx, chunk_text in enumerate(sub_chunks):
            suffix = f" (part {sub_idx + 1})" if len(sub_chunks) > 1 else ""
            docs.append(
                Document(
                    id=f"spec_{sec_idx}_{sub_idx}",
                    source="language_spec_v1.0.pdf",
                    kind="spec",
                    title=f"Spec: {first_line}{suffix}",
                    content=chunk_text,
                    metadata={"section": first_line, "part": sub_idx + 1},
                )
            )
    return docs


def collect_documents(mirust_path: Optional[Path] = None) -> List[Document]:
    """Collect structure-aware chunks from all 6 official MiRust sources."""
    paths = get_knowledge_paths(mirust_path)
    docs: List[Document] = []
    docs.extend(chunk_grammar(paths["grammar"]))
    docs.extend(chunk_static_errors(paths["static_errors"]))
    docs.extend(chunk_runtime_io(paths["runtime_io"]))
    docs.extend(chunk_examples(paths["examples_dir"]))
    docs.extend(chunk_codegen_tests(paths["codegen_tests"]))
    docs.extend(chunk_spec_pdf(paths["spec_pdf"]))
    return docs


def build_index(
    index_dir: Optional[Path] = None,
    mirust_path: Optional[Path] = None,
    use_vector: bool = True,
) -> int:
    """Build chunks.json and (optionally) the persistent ChromaDB vector index."""
    target_dir = (index_dir or settings.rag_index_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    docs = collect_documents(mirust_path)

    # 1. Save JSON chunks for BM25 and O(1) StaticError lookup
    chunks_file = target_dir / "chunks.json"
    chunks_file.write_text(
        json.dumps([d.to_dict() for d in docs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not use_vector:
        return len(docs)

    # 2. Persist vector embeddings in ChromaDB
    import chromadb
    chroma_dir = target_dir / "chroma"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection("mirust_knowledge")
    except Exception:
        pass

    collection = client.create_collection(name="mirust_knowledge")
    batch_size = 64
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        collection.add(
            ids=[d.id for d in batch],
            documents=[f"{d.title}\n{d.content}" for d in batch],
            metadatas=[
                {
                    "source": d.source,
                    "kind": d.kind,
                    "title": d.title,
                    **{k: str(v) for k, v in d.metadata.items()},
                }
                for d in batch
            ],
        )

    return len(docs)


if __name__ == "__main__":
    import os

    use_vec = os.getenv("RAG_USE_VECTOR", "true").lower() not in {"0", "false", "no"}
    count = build_index(use_vector=use_vec)
    mode_label = "BM25 + ChromaDB" if use_vec else "BM25-only"
    print(f"Built MiRust RAG index ({mode_label}) with {count} structured chunks in '{settings.rag_index_dir}'.")
