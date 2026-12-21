"""
Hybrid RAG Retriever (BM25 + ChromaDB Vector Search with Reciprocal Rank Fusion)
plus exact StaticError rule lookup for the Compiler-in-the-loop Self-Fix stage.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Protocol

from rank_bm25 import BM25Okapi

from app.config import settings
from rag.models import Document


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|->|\.\.|==|!=|<=|>=|&&|\|\|")


def _tokenize(text: str) -> List[str]:
    """Code-aware tokenizer preserving MiRust identifiers and operators."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class Retriever(Protocol):
    """Minimal retriever interface (Dependency Inversion for Orchestrator)."""

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        kinds: Optional[Iterable[str]] = None,
    ) -> List[Document]:
        ...

    def lookup_static_error(self, error_name_or_message: str) -> Optional[Document]:
        ...


class HybridRAGRetriever:
    """Combines BM25 lexical matching and ChromaDB dense vector search via RRF."""

    def __init__(self, index_dir: Optional[Path] = None, use_vector: bool = True) -> None:
        self.index_dir = (index_dir or settings.rag_index_dir).resolve()
        chunks_file = self.index_dir / "chunks.json"
        if not chunks_file.is_file():
            raise FileNotFoundError(
                f"RAG index not found at '{chunks_file}'. Run `python -m rag.ingest` first."
            )

        raw_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        self.documents: List[Document] = [Document.from_dict(item) for item in raw_chunks]
        self._doc_by_id: Dict[str, Document] = {d.id: d for d in self.documents}

        # Exact lookup table for StaticError classes (case-insensitive)
        self._static_errors: Dict[str, Document] = {
            str(d.metadata.get("error_type", "")).lower(): d
            for d in self.documents
            if d.kind == "static_error"
        }

        # In-memory BM25 index
        corpus_tokens = [_tokenize(f"{d.title}\n{d.content}") for d in self.documents]
        self._bm25 = BM25Okapi(corpus_tokens)

        # Persistent ChromaDB collection (optional toggle for lightweight tests)
        self._collection = None
        if use_vector:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
            self._collection = client.get_collection(name="mirust_knowledge")

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        kinds: Optional[Iterable[str]] = None,
    ) -> List[Document]:
        """Retrieve top-k documents using Reciprocal Rank Fusion (BM25 + Vector)."""
        allowed_kinds = set(kinds) if kinds is not None else None
        rrf_scores: Dict[str, float] = {}
        k_const = 60.0

        # 1. BM25 lexical ranking
        query_tokens = _tokenize(query)
        if query_tokens:
            bm25_scores = self._bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(self.documents)),
                key=lambda i: bm25_scores[i],
                reverse=True,
            )
            rank = 0
            for idx in ranked_indices:
                if bm25_scores[idx] <= 0:
                    break
                doc = self.documents[idx]
                if allowed_kinds is not None and doc.kind not in allowed_kinds:
                    continue
                rank += 1
                rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + 1.0 / (k_const + rank)
                if rank >= top_k * 4:
                    break

        # 2. Vector semantic ranking via ChromaDB
        if self._collection is not None:
            where = {"kind": {"$in": list(allowed_kinds)}} if allowed_kinds else None
            n_results = min(max(top_k * 4, 8), len(self.documents))
            res = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where,
            )
            ids = (res.get("ids") or [[]])[0]
            for rank, doc_id in enumerate(ids, start=1):
                if doc_id in self._doc_by_id:
                    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_const + rank)

        top_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:top_k]
        return [self._doc_by_id[doc_id] for doc_id in top_ids]

    def lookup_static_error(self, error_name_or_message: str) -> Optional[Document]:
        """Exact lookup for a MiRust StaticError class name or formatted error string."""
        cleaned = error_name_or_message.strip()
        if "(" in cleaned:
            cleaned = cleaned.split("(", 1)[0].strip()
        return self._static_errors.get(cleaned.lower())
