# MiRust AI Programming Assistant

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-17%2B%20(JVM)-ED8B00?logo=openjdk&logoColor=white)
![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder--3B-6E40C9)
![Fine-tuning](https://img.shields.io/badge/Fine--tuning-LoRA%20(Unsloth)-FF6F00)
![RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20ChromaDB-009688)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Serving](https://img.shields.io/badge/Serving-vLLM%20Serverless%20GPU-1F2937)
[![Live Playground](https://img.shields.io/badge/Live%20Demo-mirustassistant.onrender.com-22C55E)](https://mirustassistant.onrender.com)

An open-source AI Programming Assistant specialized for the **MiRust** programming language — combining **LoRA Fine-tuning**, **Structure-Aware Hybrid RAG**, and **Compiler-in-the-loop Self-Fix** verified directly by the deterministic MiRust JVM compiler.

> **Live Web Playground:** [https://mirustassistant.onrender.com](https://mirustassistant.onrender.com) *(first AI request may take ~30–60s to wake up the Scale-to-Zero GPU)*  
> **Companion Compiler Repository:** [pnxloi/MiRust](https://github.com/pnxloi/MiRust)  
> *(The MiRust language specification and compiler framework originate from the Principles of Programming Languages (CO3005) course.)*

---

## Why MiRustAssistant?

General-purpose LLMs have never seen **MiRust** during pre-training and frequently hallucinate Rust or C syntax (`println!()`, `match`, `Vec`, `Box::new`, `&mut`, missing `if`/`for` parentheses). `MiRustAssistant` solves this with 3 complementary layers:

1. **LoRA Fine-tuned Open-Source 3B Model (`Qwen2.5-Coder-3B-Instruct`)** — trained on a 100% compiler-verified dataset covering all 5 assistant tasks, merged into 16-bit `.safetensors` for fast `vLLM` Serverless GPU serving.
2. **Structure-Aware Hybrid RAG (`BM25 + ChromaDB`)** — indexes official MiRust sources without breaking syntax rules mid-chunk, plus O(1) exact `StaticError` rule lookup.
3. **Compiler-in-the-loop Self-Fix** — every generated/fixed program is verified by `check_mirust()` (and executed via `run_mirust()` with hard JVM timeout protection). On errors, the failed code, compiler diagnostic, and matching `StaticError` rule are fed back for up to 3 self-fix rounds.

---

## Fine-Tuning Evaluation (Colab GPU T4)

Evaluated on 50 held-out code tasks (`generate`, `debug`, `convert`) from `finetune/data/val.jsonl` using first-try compilation (`check_code()` **Pass@1**, before any self-fix rounds):

| Model | Passed / Total | Pass@1 | Failure Breakdown |
| :--- | :---: | :---: | :--- |
| **Baseline** (`Qwen2.5-Coder-3B-Instruct`) | 30 / 50 | **60.0%** | `parser: 18`, `checker: 1`, `lexer: 1` |
| **Fine-tuned LoRA** (`MiRust 3B`) | 48 / 50 | **96.0%** *(+36.0%)* | `parser: 1`, `checker: 1` |

---

## System Architecture

### 1. Offline Pipeline (Dataset, LoRA Training & RAG Indexing)
```text
Repo MiRust (spec, MiRust.g4, io.java, StaticError.py, examples/, tests/, compiler)
       │
       ├──► finetune/build_dataset.py (100% filtered by check_code)
       │         └──► finetune/train_lora_colab.ipynb (Colab T4, Drive checkpoints)
       │                   └──► Merged .safetensors ──► Serverless GPU (vLLM)
       │
       └──► rag/ingest.py (structure-aware chunking) ──► rag/index/ (BM25 + ChromaDB)
```

### 2. Online Pipeline (Web Playground)
```text
User (2-Column Streamlit Playground: Editor | AI Chat)
       │
       ▼
app/orchestrator.py
  ├── 1. rag/retriever.py       ──► Top-K MiRust context + StaticError rules
  ├── 2. app/llm_client.py      ──► HTTP /v1/chat/completions (vLLM Scale-to-Zero)
  └── 3. app/compiler_bridge.py ──► MiRust check_mirust() / run_mirust() (JVM)
           └── On error ──► Self-Fix loop (up to 3 rounds with error + StaticError rule)
```

---

## Project Structure

```text
MiRustAssistant/
├── app/
│   ├── config.py                 # Environment configuration (.env)
│   ├── compiler_bridge.py        # Bridge to ../MiRust/src/compiler.py
│   ├── llm_client.py             # OpenAI-compatible vLLM HTTP client (with cold-start retry)
│   ├── prompts.py                # Compact English prompts for 5 modes + Self-Fix
│   ├── orchestrator.py           # Retrieve -> Generate -> Verify -> Self-Fix loop
│   └── web.py                    # 2-column Streamlit Playground (Editor + AI Chat)
├── rag/
│   ├── models.py                 # Document data model
│   ├── ingest.py                 # Structure-aware ingestion for 6 MiRust sources
│   └── retriever.py              # Hybrid BM25 + ChromaDB RRF + exact StaticError lookup
├── finetune/
│   ├── build_dataset.py          # Compiler-verified English SFT dataset builder (391 samples)
│   ├── eval_pass1.py             # Pass@1 compiler verification evaluator
│   ├── train_lora_colab.ipynb    # Google Colab T4 LoRA training notebook (Drive checkpoints)
│   └── data/                     # Stratified train.jsonl (85%) & val.jsonl (15%)
├── deploy/
│   ├── Dockerfile.app            # Web Playground + Java 17 JRE + MiRust Compiler container
│   └── modal_vllm.py             # Modal Serverless GPU (Scale-to-Zero) vLLM server
├── tests/
│   ├── test_bridge.py            # Compiler bridge & JVM timeout tests
│   ├── test_rag.py               # Structure-aware ingest & hybrid retrieval tests
│   └── test_orchestrator.py      # Mock LLM Self-Fix loop & edge-case tests
├── .env.example
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Clone Both Repositories Side-by-Side
```bash
git clone https://github.com/pnxloi/MiRust.git
git clone https://github.com/pnxloi/MiRustAssistant.git
```

### 2. Configure Environment
```bash
cd MiRustAssistant
cp .env.example .env
# Edit .env and set LLM_BASE_URL to your vLLM endpoint
```

### 3. Build RAG Index & Launch Web Playground
```bash
pip install -r requirements.txt
python -m rag.ingest
streamlit run app/web.py
```

### 4. Deploy Serverless GPU (`vLLM` Scale-to-Zero on Modal)
```bash
modal volume create mirust-model-vol
modal volume put mirust-model-vol /path/to/merged_model /model
modal secret create mirust-vllm-secret VLLM_API_KEY="<your-secret-api-key>"
modal deploy deploy/modal_vllm.py
```

### 5. Deploy Web Playground Container (Docker / Render)
Build from the `MiRustAssistant` repository root (the Dockerfile automatically clones `pnxloi/MiRust`, installs Java JRE, generates ANTLR4 parser, and builds the RAG index):
```bash
docker build -f deploy/Dockerfile.app -t mirust-assistant .
docker run -p 8501:8501 \
  -e LLM_BASE_URL="https://<your-modal-endpoint>/v1" \
  -e LLM_API_KEY="<your-secret-api-key>" \
  -e LLM_MODEL="mirust-qwen2.5-coder-3b" \
  mirust-assistant
```

---

## Running Tests

```bash
pytest -v
```
