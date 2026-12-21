"""Shared data model for RAG knowledge base documents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class Document:
    """A single structured knowledge chunk indexed by the RAG system."""

    id: str
    source: str
    kind: str  # "spec" | "grammar" | "static_error" | "runtime_io" | "example" | "codegen_test"
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            id=data["id"],
            source=data["source"],
            kind=data["kind"],
            title=data["title"],
            content=data["content"],
            metadata=data.get("metadata", {}),
        )
