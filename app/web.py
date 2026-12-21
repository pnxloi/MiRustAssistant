"""
MiRust Web Playground & AI Programming Assistant (Streamlit).

Fixed-viewport 2-column interface (no page scroll; only editor, output, and chat scroll):
  - Left pane : MiRust source editor with inline example loader and Check / Run on JVM.
  - Right pane: MiRust AI Assistant (English) powered by Fine-tuned 3B + RAG + Self-Fix.

Run with:
    streamlit run app/web.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Dict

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

FIXED_LAYOUT_CSS = """
<style>
/* Hide Streamlit top header bar, sidebar, and footer completely */
header[data-testid="stHeader"],
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stToolbar"],
#MainMenu,
footer {
    display: none !important;
}

/* Lock outer page viewport so only inner boxes scroll */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow: hidden !important;
}

/* Clean full-bleed workspace padding */
[data-testid="stMainBlockContainer"],
.block-container {
    padding: 0.9rem 1.25rem 0.6rem 1.25rem !important;
    max-width: 100% !important;
}

/* Monospace code editor with internal scroll */
textarea[aria-label="Source Code (.mr)"] {
    font-family: "JetBrains Mono", "Fira Code", Consolas, monospace !important;
    font-size: 0.9rem !important;
    line-height: 1.45 !important;
    overflow-y: auto !important;
    resize: none !important;
}
</style>
"""


def _load_examples() -> Dict[str, str]:
    examples_dir: Path = get_knowledge_paths()["examples_dir"]
    items: Dict[str, str] = {}
    if examples_dir.is_dir():
        for path in sorted(examples_dir.glob("*.mr")):
            items[path.name] = path.read_text(encoding="utf-8")
    return items


@st.cache_resource(show_spinner=False)
def _get_retriever() -> HybridRAGRetriever:
    use_vec = os.getenv("RAG_USE_VECTOR", "true").lower() not in {"0", "false", "no"}
    chunks_file = settings.rag_index_dir / "chunks.json"
    if not chunks_file.is_file():
        build_index(index_dir=settings.rag_index_dir, use_vector=use_vec)
    return HybridRAGRetriever(index_dir=settings.rag_index_dir, use_vector=use_vec)


def _get_orchestrator() -> AssistantOrchestrator:
    llm = VLLMClient(base_url=settings.llm_base_url, model=settings.llm_model)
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
    st.set_page_config(
        page_title="MiRust Playground & AI Assistant",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(FIXED_LAYOUT_CSS, unsafe_allow_html=True)

    if "editor_code" not in st.session_state:
        st.session_state["editor_code"] = DEFAULT_CODE
    if "compiler_output" not in st.session_state:
        st.session_state["compiler_output"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "gpu_warmed" not in st.session_state:
        st.session_state["gpu_warmed"] = False

    examples = _load_examples()
    example_names = ["(Custom / Current)"] + list(examples.keys())

    left_col, right_col = st.columns([1.05, 1.0], gap="medium")

    # Left column: Inline Example Loader + Editor + Scrollable Output Box
    with left_col:
        ex_col, load_col, chk_col, run_col = st.columns([2.2, 0.8, 0.9, 1.0])
        with ex_col:
            selected_example = st.selectbox(
                "Example",
                options=example_names,
                label_visibility="collapsed",
            )
        with load_col:
            if st.button("Load", use_container_width=True, disabled=(selected_example == "(Custom / Current)")):
                st.session_state["editor_code"] = examples[selected_example]
                st.session_state["compiler_output"] = None
                st.rerun()
        with chk_col:
            check_clicked = st.button("Check", use_container_width=True)
        with run_col:
            run_clicked = st.button("Run (JVM)", type="primary", use_container_width=True)

        st.session_state["editor_code"] = st.text_area(
            "Source Code (.mr)",
            value=st.session_state["editor_code"],
            height=430,
            label_visibility="collapsed",
        )

        if check_clicked:
            st.session_state["compiler_output"] = check_code(st.session_state["editor_code"])
        if run_clicked:
            st.session_state["compiler_output"] = run_code(st.session_state["editor_code"])

        output_box = st.container(height=180, border=True)
        with output_box:
            if st.session_state["compiler_output"] is not None:
                _render_compiler_result(st.session_state["compiler_output"])
            else:
                st.caption("Compiler & JVM output will appear here.")

    # Right column: Mode Controls + Scrollable Chatbox + Fixed Input
    with right_col:
        mode_col, run_col = st.columns([2.4, 1.0])
        with mode_col:
            mode: TaskMode = st.selectbox(
                "Mode",
                options=list(MODE_LABELS.keys()),
                format_func=lambda m: MODE_LABELS[m],
                label_visibility="collapsed",
            )
        with run_col:
            auto_run = st.checkbox("Auto-run", value=True)

        chat_box = st.container(height=550, border=True)
        prompt = st.chat_input("Ask MiRustAssistant in English...")

        with chat_box:
            if not st.session_state["chat_history"] and not prompt:
                st.caption("Ask MiRustAssistant in English. Generated code is automatically verified by the MiRust compiler.")

            for idx, item in enumerate(st.session_state["chat_history"]):
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
                    meta = item.get("meta")
                    if meta and meta.get("mode") in {"generate", "debug", "convert"}:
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

                        if meta.get("code"):
                            if st.button("Send Code to Editor", key=f"load_code_{idx}"):
                                st.session_state["editor_code"] = meta["code"]
                                st.rerun()

            # Handle new prompt directly inside chat_box so loading status appears in the chat
            if prompt:
                st.session_state["chat_history"].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                source_for_mode = (
                    st.session_state["editor_code"] if mode in {"debug", "explain_error"} else None
                )
                wait_msg = (
                    "Please wait a moment — waking up the GPU server for the first request (~30–60s) and verifying with the MiRust compiler..."
                    if not st.session_state["gpu_warmed"]
                    else "Generating and verifying with the MiRust compiler..."
                )

                with st.chat_message("assistant"):
                    with st.spinner(wait_msg):
                        try:
                            orch = _get_orchestrator()
                            resp = orch.handle(
                                user_input=prompt,
                                mode=mode,
                                source_code=source_for_mode,
                                auto_run=auto_run,
                            )
                            st.session_state["gpu_warmed"] = True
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
                                    "content": f"**Error contacting assistant backend:** `{err}`",
                                }
                            )
                st.rerun()


if __name__ == "__main__":
    main()
