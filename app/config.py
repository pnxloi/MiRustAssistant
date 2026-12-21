"""
Centralized configuration for MiRustAssistant.

Loads settings from environment variables (and `.env` if present), with clean
defaults pointing to the sibling `../MiRust` repository and a 3B Qwen2.5-Coder
vLLM endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


@dataclass(frozen=True)
class Settings:
    mirust_path: Path
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout: float
    compiler_timeout: float
    max_fix_rounds: int
    rag_index_dir: Path
    rag_top_k: int


def load_settings() -> Settings:
    return Settings(
        mirust_path=_resolve_path(os.getenv("MIRUST_PATH", "../MiRust")),
        llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", "EMPTY"),
        llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct"),
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "120")),
        compiler_timeout=float(os.getenv("COMPILER_TIMEOUT", "5.0")),
        max_fix_rounds=int(os.getenv("MAX_FIX_ROUNDS", "3")),
        rag_index_dir=_resolve_path(os.getenv("RAG_INDEX_DIR", "rag/index")),
        rag_top_k=int(os.getenv("RAG_TOP_K", "4")),
    )


settings = load_settings()
