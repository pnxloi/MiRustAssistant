# MiRust AI Programming Assistant

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-17%2B%20(JVM)-ED8B00?logo=openjdk&logoColor=white)
![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder--3B-6E40C9)
![Fine-tuning](https://img.shields.io/badge/Fine--tuning-LoRA%20(Unsloth)-FF6F00)
![Pass@1](https://img.shields.io/badge/Pass%401-96.0%25%20(%2B36%25)-22C55E)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![Live Playground](https://img.shields.io/badge/Live%20Demo-mirustassistant.onrender.com-22C55E)](https://mirustassistant.onrender.com)

An open-source AI Programming Assistant specialized for the **MiRust** programming language — combining **LoRA Fine-tuning**, **Structure-Aware RAG**, and **Compiler-in-the-loop Self-Fix** verified directly by the deterministic MiRust JVM compiler.

> **Live Web Playground:** [https://mirustassistant.onrender.com](https://mirustassistant.onrender.com)  
> **Companion Compiler Repository:** [pnxloi/MiRust](https://github.com/pnxloi/MiRust)

![MiRust Web Playground](docs/playground.png)

---

## Key Features

- **Verified Code Generation:** Generates complete MiRust programs from English descriptions and validates every output with the real MiRust compiler.
- **Compiler-in-the-loop Self-Fix:** On syntax or static semantic errors, automatically feeds the failed code, compiler diagnostic, and matching `StaticError` rule back to the model for up to 3 self-fix rounds.
- **5 Focused Assistant Modes:** Generate Code, Debug & Fix Editor Code, Explain Compiler Error, Convert (`C / Python / Rust -> MiRust`), and Quick Q&A.
- **2-Column Web Playground:** Fixed-viewport interface with a MiRust code editor + inline example loader + JVM runner on the left, and the verified AI assistant chat on the right.
- **100% Open-Source Stack:** Fine-tuned `Qwen2.5-Coder-3B-Instruct` served via **vLLM** on **Serverless GPU (Scale-to-Zero)** — zero commercial LLM API dependencies.

---

## Fine-Tuning Evaluation (Colab GPU T4)

Evaluated on 50 held-out code tasks (`generate`, `debug`, `convert`) from `finetune/data/val.jsonl` using first-try compilation (`check_code()` **Pass@1**, prior to any self-fix rounds):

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
       ├──► finetune/build_dataset.py (391 samples, 100% verified by check_code)
       │         └──► finetune/train_lora_colab.ipynb (Colab T4, Google Drive checkpoints)
       │                   └──► Merged .safetensors ──► Modal Serverless GPU (vLLM)
       │
       └──► rag/ingest.py (structure-aware chunking) ──► rag/index/ (BM25 + ChromaDB)
```

### 2. Online Pipeline (Web Playground)
```text
User (2-Column Streamlit Playground: Editor | AI Chat)
       │
       ▼
app/orchestrator.py
  ├── 1. rag/retriever.py       ──► Top-K MiRust context + O(1) StaticError lookup
  ├── 2. app/llm_client.py      ──► HTTP /v1/chat/completions (vLLM Scale-to-Zero)
  └── 3. app/compiler_bridge.py ──► MiRust check_mirust() / run_mirust() (JVM)
           └── On error ──► Self-Fix loop (up to 3 rounds with error + StaticError rule)
```

---

## Dependencies

| Dependency | Purpose |
| :--- | :--- |
| **Python 3.11+** & **Java 17+ JRE** | App runtime and MiRust JVM bytecode execution |
| `antlr4-python3-runtime==4.13.2` | Executing MiRust Lexer/Parser via `compiler_bridge.py` |
| `httpx`, `python-dotenv` | vLLM HTTP client (with cold-start retries) and `.env` config |
| `pypdf`, `rank-bm25`, `chromadb` | Structure-aware RAG ingestion & Hybrid BM25 + Vector retrieval |
| `streamlit` | 2-column Web Playground UI |
| `pytest==8.2.2` | Automated unit testing |
| `unsloth`, `trl`, `peft`, `vllm`, `modal` | Offline LoRA fine-tuning (Colab T4) & Serverless GPU serving |

---

## Installation & Usage

### 1. Local Setup
Clone both repositories side-by-side:
```bash
git clone https://github.com/pnxloi/MiRust.git
git clone https://github.com/pnxloi/MiRustAssistant.git
```

Configure environment and launch the Web Playground:
```bash
cd MiRustAssistant
cp .env.example .env
# Set LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL in .env

pip install -r requirements.txt
python -m rag.ingest
streamlit run app/web.py
```

### 2. Fine-Tuning on Google Colab (GPU T4)
1. Upload [finetune/train_lora_colab.ipynb](finetune/train_lora_colab.ipynb) to Google Colab and select **T4 GPU**.
2. Run Cells 1–7 to mount Google Drive (auto-saves checkpoints every 50 steps with resume support), build the compiler-verified dataset, measure **Baseline vs Fine-tuned Pass@1**, and export the merged 16-bit `.safetensors` model to Google Drive.

### 3. Deploy Serverless GPU (`vLLM` Scale-to-Zero on Modal)
```bash
modal volume create mirust-model-vol
modal volume put mirust-model-vol /path/to/merged_model /model
modal secret create mirust-vllm-secret VLLM_API_KEY="<your-secret-api-key>"
modal deploy deploy/modal_vllm.py
```

### 4. Deploy Web Playground (Docker / Render)
```bash
docker build -f deploy/Dockerfile.app -t mirust-assistant .
docker run -p 8501:8501 \
  -e LLM_BASE_URL="https://<your-modal-endpoint>/v1" \
  -e LLM_API_KEY="<your-secret-api-key>" \
  -e LLM_MODEL="mirust-qwen2.5-coder-3b" \
  mirust-assistant
```

### 5. Running Tests
```bash
pytest -v
```

---

## Troubleshooting & FAQ

- **Why does the first AI request take ~30–60 seconds?**  
  The GPU backend runs on **Modal Serverless GPU (Scale-to-Zero)** (`scaledown_window=120s`). After idle periods, the first request wakes up the T4 container and loads the 3B model; subsequent requests respond in ~1–3 seconds.
- **`401 Unauthorized` from vLLM endpoint:**  
  Ensure `LLM_API_KEY` in `.env` / Render matches `VLLM_API_KEY` in the Modal secret `mirust-vllm-secret`.
- **Out-of-memory on 512 MB RAM free hosting (e.g. Render Free):**  
  Set `RAG_USE_VECTOR=false` (default in `deploy/Dockerfile.app`) to run lightweight BM25 + O(1) `StaticError` lookup without loading the ONNX embedding model into RAM.
- **`MiRust repository not found`:**  
  Ensure `MiRust/` sits next to `MiRustAssistant/` or set `MIRUST_PATH` in `.env`.

---

## Known Limitations

- Prompts are designed for **English** input to maximize accuracy on the compact 3B model.
- Covers MiRust v1.0 specification features only; infinite loops are terminated by the hard JVM timeout (`COMPILER_TIMEOUT=5.0s`).

---

## Project Structure

```text
MiRustAssistant/
├── app/
│   ├── config.py                 # Environment configuration (.env)
│   ├── compiler_bridge.py        # Bridge to MiRust/src/compiler.py
│   ├── llm_client.py             # OpenAI-compatible vLLM HTTP client
│   ├── prompts.py                # Compact prompts for 5 modes + Self-Fix
│   ├── orchestrator.py           # Retrieve -> Generate -> Verify -> Self-Fix loop
│   └── web.py                    # Fixed-viewport 2-column Streamlit Playground
├── rag/
│   ├── models.py                 # Document data model
│   ├── ingest.py                 # Structure-aware ingestion for 6 MiRust sources
│   └── retriever.py              # Hybrid BM25 + ChromaDB RRF + StaticError lookup
├── finetune/
│   ├── build_dataset.py          # Compiler-verified SFT dataset builder (391 samples)
│   ├── eval_pass1.py             # Pass@1 compiler verification evaluator
│   ├── train_lora_colab.ipynb    # Google Colab T4 LoRA training notebook
│   └── data/                     # Stratified train.jsonl (85%) & val.jsonl (15%)
├── deploy/
│   ├── Dockerfile.app            # Render-ready container (Streamlit + Java JRE + MiRust)
│   └── modal_vllm.py             # Modal Serverless GPU vLLM server (API-key locked, max 1 GPU)
├── tests/                        # Bridge, RAG, and Mock-LLM Orchestrator tests
├── .env.example
├── pytest.ini
└── requirements.txt
```

---

## Contributing & Support

- **Issues & Feedback:** Open an issue at [github.com/pnxloi/MiRustAssistant/issues](https://github.com/pnxloi/MiRustAssistant/issues).
- **Pull Requests:** Fork the repository, follow SOLID & KISS principles, ensure `pytest -v` passes, and open a PR describing your changes.

---

## Acknowledgments & License

- **MiRust Language & Compiler Framework:** Originating from the **Principles of Programming Languages (CO3005)** course ([pnxloi/MiRust](https://github.com/pnxloi/MiRust)).
- **Open-Source Ecosystem:** Built with [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) (Apache 2.0), [Unsloth](https://github.com/unslothai/unsloth), [vLLM](https://github.com/vllm-project/vllm), [ChromaDB](https://www.trychroma.com/), and [Streamlit](https://streamlit.io/).
- **License:** MIT License (for the `MiRustAssistant` codebase).

---

## Changelog

- **v1.0.0** — Compiler bridge, structure-aware Hybrid RAG (208 chunks), verified Self-Fix orchestrator, 391-sample compiler-verified English SFT dataset, LoRA fine-tuning (**60.0% → 96.0% Pass@1**), 2-column Streamlit Playground, Modal Serverless GPU (`vLLM`) and Render Docker deployment.
