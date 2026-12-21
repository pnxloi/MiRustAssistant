"""Tests for MiRust RAG structure-aware ingestion and hybrid retrieval."""

from pathlib import Path

from rag.ingest import build_index, collect_documents
from rag.retriever import HybridRAGRetriever


def test_collect_documents_covers_all_six_sources():
    docs = collect_documents()
    kinds = {d.kind for d in docs}
    assert kinds == {"grammar", "static_error", "runtime_io", "example", "codegen_test", "spec"}

    # Verify all 10 examples and all 11 static error subclasses are preserved intact
    examples = [d for d in docs if d.kind == "example"]
    static_errors = [d for d in docs if d.kind == "static_error"]
    assert len(examples) == 10
    assert len(static_errors) == 11


def test_build_index_and_hybrid_retrieval(tmp_path: Path):
    index_dir = tmp_path / "rag_index"
    count = build_index(index_dir=index_dir)
    assert count > 100

    retriever = HybridRAGRetriever(index_dir=index_dir, use_vector=True)

    # 1. Exact StaticError lookup (both bare name and compiler-formatted error string)
    err_doc = retriever.lookup_static_error("UseAfterMoveOrUninitialized(b)")
    assert err_doc is not None
    assert err_doc.metadata["error_type"] == "UseAfterMoveOrUninitialized"

    # 2. Lexical + semantic query for Box_new / nil / linked list
    box_docs = retriever.retrieve("Box_new nil linked list dereference", top_k=4)
    assert len(box_docs) == 4
    assert any("Box_new" in d.content for d in box_docs)

    # 3. Built-in I/O query finds io.java or hello_io example
    io_docs = retriever.retrieve("how to print string and i32 in MiRust", top_k=4)
    assert any("println_string" in d.content for d in io_docs)

    # 4. Kind filter works cleanly
    only_examples = retriever.retrieve("bubble sort binary search array", top_k=2, kinds=["example"])
    assert len(only_examples) >= 1
    assert all(d.kind == "example" for d in only_examples)
    assert any("05_arrays_algorithms.mr" in d.source for d in only_examples)
