"""
Unit tests for AssistantOrchestrator using a mock LLM + mock Retriever
against the real MiRust compiler (check_code / run_code).
"""

from typing import Dict, Iterable, List, Optional

from app.orchestrator import AssistantOrchestrator
from rag.models import Document


class FakeLLM:
    """Deterministic mock LLM returning queued responses and recording prompts."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[List[Dict[str, str]]] = []

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append([dict(m) for m in messages])
        assert self._responses, "FakeLLM ran out of scripted responses"
        return self._responses.pop(0)


class FakeRetriever:
    """Lightweight mock Retriever returning static MiRust docs and StaticError rules."""

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        kinds: Optional[Iterable[str]] = None,
    ) -> List[Document]:
        return [
            Document(
                id="runtime_io_api",
                source="io.java",
                kind="runtime_io",
                title="Built-in Runtime API",
                content="Use println_i32(i32) and println_string(string).",
            )
        ]

    def lookup_static_error(self, error_name_or_message: str) -> Optional[Document]:
        if "CannotAssignToConstant" in error_name_or_message:
            return Document(
                id="static_error_CannotAssignToConstant",
                source="StaticError.py",
                kind="static_error",
                title="StaticError: CannotAssignToConstant",
                content="Rule: Declare mutable variables with `let mut` before reassigning.",
                metadata={"error_type": "CannotAssignToConstant"},
            )
        return None


def test_generate_passes_on_first_try_and_runs():
    llm = FakeLLM(
        [
            "Here is the program:\n```mirust\nfn main() {\n    println_i32(40 + 2);\n}\n```"
        ]
    )
    orch = AssistantOrchestrator(llm=llm, retriever=FakeRetriever(), max_fix_rounds=2)

    res = orch.handle("Print 42", mode="generate", auto_run=True)

    assert res.ok is True
    assert res.verified is True
    assert res.fix_rounds == 0
    assert res.run_result is not None
    assert res.run_result["stdout"].strip() == "42"
    assert len(llm.calls) == 1


def test_generate_self_fixes_on_round_2_with_static_error_rule():
    # Round 1: immutable `let x` reassigned -> CannotAssignToConstant
    # Round 2: fixed with `let mut x` -> compiles & runs cleanly
    llm = FakeLLM(
        [
            "```mirust\nfn main() {\n    let x: i32 = 1;\n    x = 2;\n    println_i32(x);\n}\n```",
            "Fixed mutability:\n```mirust\nfn main() {\n    let mut x: i32 = 1;\n    x = 2;\n    println_i32(x);\n}\n```",
        ]
    )
    orch = AssistantOrchestrator(llm=llm, retriever=FakeRetriever(), max_fix_rounds=2)

    res = orch.handle("Increment x and print it", mode="generate", auto_run=True)

    assert res.ok is True
    assert res.verified is True
    assert res.fix_rounds == 1
    assert res.run_result["stdout"].strip() == "2"

    # Verify the self-fix prompt included both the compiler error AND the StaticError rule
    second_turn = llm.calls[1][-1]["content"]
    assert "CannotAssignToConstant" in second_turn
    assert "let mut" in second_turn


def test_generate_stops_cleanly_after_max_fix_rounds():
    # Every response has a type mismatch; orchestrator must stop at max_fix_rounds=2
    broken = '```mirust\nfn main() {\n    let x: i32 = "wrong";\n}\n```'
    llm = FakeLLM([broken, broken, broken])
    orch = AssistantOrchestrator(llm=llm, retriever=FakeRetriever(), max_fix_rounds=2)

    res = orch.handle("Broken code", mode="generate", auto_run=True)

    assert res.ok is False
    assert res.verified is False
    assert res.fix_rounds == 2
    assert len(llm.calls) == 3  # 1 initial + 2 self-fix rounds
    assert res.check_result is not None
    assert res.check_result["stage"] == "checker"
    assert res.check_result["error"]


def test_debug_mode_checks_user_code_upfront():
    broken_user_code = "fn main() { let x: i32 = 5; x = 10; println_i32(x); }"
    llm = FakeLLM(
        [
            "Use `let mut`:\n```mirust\nfn main() {\n    let mut x: i32 = 5;\n    x = 10;\n    println_i32(x);\n}\n```"
        ]
    )
    orch = AssistantOrchestrator(llm=llm, retriever=FakeRetriever(), max_fix_rounds=2)

    res = orch.handle("Fix my code", mode="debug", source_code=broken_user_code, auto_run=True)

    assert res.ok is True
    assert res.verified is True
    assert res.fix_rounds == 0
    assert res.run_result["stdout"].strip() == "10"
    # Initial prompt already contained the upfront compiler error
    assert "CannotAssignToConstant" in llm.calls[0][1]["content"]


def test_qa_mode_skips_compiler_loop():
    llm = FakeLLM(["In MiRust, use `Box_new(val)` to allocate on the heap."])
    orch = AssistantOrchestrator(llm=llm, retriever=FakeRetriever())

    res = orch.handle("How do I allocate a Box in MiRust?", mode="qa")

    assert res.ok is True
    assert "Box_new" in res.answer
    assert res.fix_rounds == 0
    assert res.run_result is None
