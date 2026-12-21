"""
Assistant Orchestrator implementing the RAG + Compiler-in-the-loop workflow:
  Retrieve -> Generate -> Verify (check_code / run_code) -> Self-Fix (up to N rounds).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional

from app.compiler_bridge import check_code, run_code
from app.config import settings
from app.llm_client import LLMClient
from app.prompts import TaskMode, build_initial_messages, build_self_fix_message
from rag.models import Document
from rag.retriever import Retriever


_CODE_BLOCK_RE = re.compile(r"```(?:mirust|rust|c)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_VERIFY_MODES = {"generate", "debug", "convert"}


def extract_mirust_code(text: str) -> Optional[str]:
    """Extract the last fenced code block from an LLM response."""
    matches = _CODE_BLOCK_RE.findall(text)
    if not matches:
        return None
    code = matches[-1].strip()
    return code or None


@dataclass
class AssistantResponse:
    """Structured result returned by the Orchestrator to Web UI / CLI."""

    ok: bool
    mode: TaskMode
    answer: str
    code: Optional[str] = None
    verified: bool = False
    fix_rounds: int = 0
    check_result: Optional[Dict[str, Any]] = None
    run_result: Optional[Dict[str, Any]] = None
    retrieved_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AssistantOrchestrator:
    """Coordinates RAG retrieval, LLM generation, compiler verification, and Self-Fix."""

    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        checker: Callable[[str], Dict[str, Any]] = check_code,
        runner: Callable[[str], Dict[str, Any]] = run_code,
        max_fix_rounds: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.checker = checker
        self.runner = runner
        self.max_fix_rounds = settings.max_fix_rounds if max_fix_rounds is None else max_fix_rounds
        self.top_k = settings.rag_top_k if top_k is None else top_k

    def handle(
        self,
        user_input: str,
        mode: TaskMode = "generate",
        source_code: Optional[str] = None,
        auto_run: bool = True,
    ) -> AssistantResponse:
        """Process a user request across any of the 5 MiRust assistant modes."""
        initial_check: Optional[Dict[str, Any]] = None
        initial_error_rule: Optional[Document] = None

        # For debug / explain_error, run compiler upfront on user's MiRust code
        if mode in {"debug", "explain_error"} and source_code and source_code.strip():
            initial_check = self.checker(source_code)
            if not initial_check.get("ok"):
                initial_error_rule = self._lookup_error_rule(initial_check)

        # 1. Retrieve relevant MiRust context from RAG
        query = self._build_retrieval_query(user_input, source_code, initial_check)
        rag_docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieved_sources = [f"{d.title} ({d.source})" for d in rag_docs]

        # 2. Initial LLM generation
        messages = build_initial_messages(
            mode=mode,
            user_input=user_input,
            rag_docs=rag_docs,
            source_code=source_code,
            compiler_result=initial_check,
            error_rule_doc=initial_error_rule,
        )
        answer = self.llm.chat(messages)

        # Modes that do not require generating & compiling new MiRust code
        if mode not in _CODE_VERIFY_MODES:
            return AssistantResponse(
                ok=True,
                mode=mode,
                answer=answer,
                code=source_code,
                verified=bool(initial_check and initial_check.get("ok")),
                check_result=initial_check,
                retrieved_sources=retrieved_sources,
            )

        # 3. Verify generated code & Self-Fix loop (up to max_fix_rounds)
        code = extract_mirust_code(answer)
        if not code:
            return AssistantResponse(
                ok=False,
                mode=mode,
                answer=answer,
                code=None,
                verified=False,
                check_result={
                    "ok": False,
                    "stage": "extract",
                    "error": "Assistant response did not contain a MiRust code block.",
                    "error_type": "NoCodeBlock",
                },
                retrieved_sources=retrieved_sources,
            )

        check_res = self.checker(code)
        fix_rounds = 0

        while not check_res.get("ok") and fix_rounds < self.max_fix_rounds:
            fix_rounds += 1
            error_rule = self._lookup_error_rule(check_res)
            messages.append({"role": "assistant", "content": answer})
            messages.append(build_self_fix_message(code, check_res, error_rule))

            answer = self.llm.chat(messages)
            candidate = extract_mirust_code(answer)
            if not candidate:
                break
            code = candidate
            check_res = self.checker(code)

        if not check_res.get("ok"):
            return AssistantResponse(
                ok=False,
                mode=mode,
                answer=answer,
                code=code,
                verified=False,
                fix_rounds=fix_rounds,
                check_result=check_res,
                retrieved_sources=retrieved_sources,
            )

        # 4. Optionally execute verified code on the JVM
        run_res = self.runner(code) if auto_run else None
        return AssistantResponse(
            ok=True if run_res is None else bool(run_res.get("ok")),
            mode=mode,
            answer=answer,
            code=code,
            verified=True,
            fix_rounds=fix_rounds,
            check_result=check_res,
            run_result=run_res,
            retrieved_sources=retrieved_sources,
        )

    def _lookup_error_rule(self, check_res: Dict[str, Any]) -> Optional[Document]:
        err_type = check_res.get("error_type") or ""
        err_msg = check_res.get("error") or ""
        return self.retriever.lookup_static_error(err_type) or self.retriever.lookup_static_error(err_msg)

    @staticmethod
    def _build_retrieval_query(
        user_input: str,
        source_code: Optional[str],
        check_res: Optional[Dict[str, Any]],
    ) -> str:
        parts = [user_input.strip()]
        if check_res and not check_res.get("ok"):
            parts.append(str(check_res.get("error_type") or ""))
            parts.append(str(check_res.get("error") or ""))
        if source_code:
            parts.append(source_code[:300])
        return " ".join(p for p in parts if p)
