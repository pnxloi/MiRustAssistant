"""
MiRust Web Playground & AI Programming Assistant (Streamlit).

Two-pane interface:
  - Left pane : MiRust source editor with direct Check / Run on the JVM + example loader.
  - Right pane: MiRust AI Assistant (English) powered by Fine-tuned 3B + RAG + Self-Fix.

Run with:
    streamlit run app/web.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Dict, List

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from app.compiler_bridge import check_code, get_knowledge_paths, run_code
from app.config import settings
from app.llm_client import VLLMClient
from app.orchestrator import AssistantOrchestrator
from app.prompts import TaskMode
from rag.ingest import build_index
from rag.retriever import HybridRAGRetriever


DEFAULT_CODE = """fn main() {
    println_string("Hello, MiRust!");
    for (i in 1 .. 6) {
        print_i32(i);
        print_string(" ");
    }
    println();
}
"""

MODE_LABELS: Dict[TaskMode, str] = {
    "generate": "Generate MiRust Code",
    "debug": "Debug & Fix Editor Code",
    "explain_error": "Explain Compiler Error",
    "convert": "Convert (C / Python / Rust -> MiRust)",
    "qa": "Quick Q&A",
}


def _load_examples() -> Dict[str, str]:
    examples_dir: Path = get_knowledge_paths()["examples_dir"]
    items: Dict[str, str] = {}
    if examples_dir.is_dir():
        for path in sorted(examples_dir.glob("*.mr")):
            items[path.name] = path.read_text(encoding="utf-8")
    return items


@st.cache_resource(show_spinner="Loading RAG index...")
def _get_retriever() -> HybridRAGRetriever:
    use_vec = os.getenv("RAG_USE_VECTOR", "true").lower() not in {"0", "false", "no"}
    chunks_file = settings.rag_index_dir / "chunks.json"
    if not chunks_file.is_file():
        build_index(index_dir=settings.rag_index_dir, use_vector=use_vec)
    return HybridRAGRetriever(index_dir=settings.rag_index_dir, use_vector=use_vec)


def _get_orchestrator(base_url: str, model: str) -> AssistantOrchestrator:
    llm = VLLMClient(base_url=base_url, model=model)
    retriever = _get_retriever()
    return AssistantOrchestrator(llm=llm, retriever=retriever)


def _render_compiler_result(res: Dict) -> None:
    if res["ok"]:
        if "stdout" in res:
            st.success("Compiled and executed successfully.")
            st.code(res["stdout"] or "(no output)", language="text")
        else:
            st.success("Syntax and static semantic checks passed.")
    else:
        loc = f" (line {res['line']})" if res.get("line") is not None else ""
        st.error(f"[{res['stage'].upper()} / {res.get('error_type', 'Error')}]{loc}: {res.get('error')}")
        if res.get("stdout"):
            st.code(res["stdout"], language="text")


def main() -> None:
    st.set_page_config(page_title="MiRust Playground & AI Assistant", layout="wide")
    st.title("MiRust Language Playground & AI Assistant")

    if "editor_code" not in st.session_state:
        st.session_state["editor_code"] = DEFAULT_CODE
    if "compiler_output" not in st.session_state:
        st.session_state["compiler_output"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Sidebar: endpoint config & example loader
    with st.sidebar:
        st.header("Configuration")
        llm_url = st.text_input("vLLM Endpoint URL", value=settings.llm_base_url)
        llm_model = st.text_input("Model Name", value=settings.llm_model)
        st.caption(f"MiRust repo: `{settings.mirust_path}`")

        st.divider()
        st.header("Load Verified Example")
        examples = _load_examples()
        if examples:
            selected = st.selectbox("Choose `.mr` example", list(examples.keys()))
            if st.button("Load into Editor", use_container_width=True):
                st.session_state["editor_code"] = examples[selected]
                st.session_state["compiler_output"] = None
                st.rerun()

        st.divider()
        if st.button("Rebuild RAG Index", use_container_width=True):
            with st.spinner("Indexing MiRust knowledge base..."):
                count = build_index(index_dir=settings.rag_index_dir)
                _get_retriever.clear()
            st.success(f"Indexed {count} structured chunks.")

    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    # Left column: Editor + direct JVM Check / Run
    with left_col:
        st.subheader("MiRust Editor")
        st.session_state["editor_code"] = st.text_area(
            "Source Code (.mr)",
            value=st.session_state["editor_code"],
            height=420,
            label_visibility="collapsed",
        )

        btn_check, btn_run = st.columns(2)
        with btn_check:
            if st.button("Check Syntax & Types", use_container_width=True):
                st.session_state["compiler_output"] = check_code(st.session_state["editor_code"])
        with btn_run:
            if st.button("Compile & Run (JVM)", type="primary", use_container_width=True):
                st.session_state["compiler_output"] = run_code(st.session_state["editor_code"])

        if st.session_state["compiler_output"] is not None:
            st.markdown("**Compiler Output**")
            _render_compiler_result(st.session_state["compiler_output"])

    # Right column: AI Assistant Chat
    with right_col:
        st.subheader("MiRust AI Assistant")
        mode_col, run_col = st.columns([2, 1])
        with mode_col:
            mode: TaskMode = st.selectbox(
                "Mode",
                options=list(MODE_LABELS.keys()),
                format_func=lambda m: MODE_LABELS[m],
                label_visibility="collapsed",
            )
        with run_col:
            auto_run = st.checkbox("Auto-run", value=True)

        st.caption("Ask in English. Code responses are automatically checked by the MiRust compiler.")

        chat_box = st.container(height=420)
        with chat_box:
            for idx, item in enumerate(st.session_state["chat_history"]):
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
                    meta = item.get("meta")
                    if meta:
                        if meta.get("verified"):
                            st.success(f"Compiler Verified (self-fix rounds: {meta['fix_rounds']})")
                        elif meta.get("check_result") and not meta["check_result"].get("ok"):
                            err = meta["check_result"]
                            st.warning(
                                f"Unverified after {meta['fix_rounds']} self-fix round(s) "
                                f"[{err.get('stage')}/{err.get('error_type')}]: {err.get('error')}"
                            )

                        run_res = meta.get("run_result")
                        if run_res and run_res.get("ok"):
                            with st.expander("JVM Output", expanded=True):
                                st.code(run_res.get("stdout") or "(no output)", language="text")

                        sources: List[str] = meta.get("retrieved_sources") or []
                        if sources:
                            with st.expander("RAG References"):
                                for src in sources:
                                    st.markdown(f"- {src}")

                        if meta.get("code"):
                            if st.button("Send Code to Editor", key=f"load_code_{idx}"):
                                st.session_state["editor_code"] = meta["code"]
                                st.rerun()

        prompt = st.chat_input("Ask MiRustAssistant in English...")
        if prompt:
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            source_for_mode = (
                st.session_state["editor_code"] if mode in {"debug", "explain_error"} else None
            )
            try:
                with st.spinner("Retrieving context, generating, and verifying with MiRust compiler..."):
                    orch = _get_orchestrator(llm_url, llm_model)
                    resp = orch.handle(
                        user_input=prompt,
                        mode=mode,
                        source_code=source_for_mode,
                        auto_run=auto_run,
                    )
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": resp.answer,
                        "meta": resp.to_dict(),
                    }
                )
            except Exception as err:
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": f"**Error contacting LLM/RAG backend:** `{err}`",
                    }
                )
            st.rerun()


if __name__ == "__main__":
    main()
