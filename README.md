# MiRust AI Programming Assistant

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-17%2B%20(JVM)-ED8B00?logo=openjdk&logoColor=white)
![Model](https://img.shields.io/badge/Model-Qwen2.5--Coder--3B%20(LoRA)-6E40C9)
![Pass@1](https://img.shields.io/badge/Pass%401-96.0%25%20(%2B36%25)-22C55E)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![Live Playground](https://img.shields.io/badge/Live%20Playground-mirustassistant.onrender.com-22C55E)](https://mirustassistant.onrender.com)

An AI Programming Assistant and interactive **Web Playground** built specifically for the **MiRust** programming language. Unlike general-purpose chatbots that frequently hallucinate Rust or C syntax (`println!()`, `match`, `Vec`, `Box::new`), every MiRust program generated or fixed by **MiRustAssistant** is automatically verified by the real MiRust JVM compiler.

> **Try It Now (Live Playground):** [https://mirustassistant.onrender.com](https://mirustassistant.onrender.com)  
> **MiRust Compiler Repository:** [pnxloi/MiRust](https://github.com/pnxloi/MiRust)

![MiRust Web Playground](docs/playground.png)

---

## What It Can Do (5 Core Modes)

| Mode | Purpose | Example Prompt |
| :--- | :--- | :--- |
| **Generate MiRust Code** | Write a complete, compiler-verified MiRust program from an English description. | *"Write a MiRust program using recursion to compute factorial of 6 and print the result."* |
| **Debug & Fix Editor Code** | Automatically compiles the code in your left editor, diagnoses the error, and returns a verified fix. | *"Fix my MiRust code so it compiles and runs."* |
| **Explain Compiler Error** | Translates terse Lexer / Parser / StaticChecker errors into clear explanations and fixes. | *"Why does this code fail to compile in MiRust and how should I fix it?"* |
| **Convert (`C / Python / Rust -> MiRust`)** | Translates algorithms from C, Python, or Rust into valid MiRust syntax and types. | *"Convert this Python `is_prime` function into valid MiRust."* |
| **Quick Q&A** | Answers syntax and semantics questions (`let mut`, `Box_new`, `nil`, `[T; N]`, `switch`, `io`). | *"How do `Box<T>`, `nil`, and `(*bp).field` work in MiRust?"* |

---

## How to Use the Web Playground

Open **[https://mirustassistant.onrender.com](https://mirustassistant.onrender.com)** — no installation required.

### Left Pane — MiRust Editor & JVM Runner
1. **Write or Load Code:** Type MiRust code directly in the editor, or pick one of the **10 verified `.mr` examples** from the top-left dropdown and click **Load**.
2. **Check Syntax & Types:** Click **Check** to run lexical, syntax, and static semantic analysis without executing.
3. **Compile & Run:** Click **Run (JVM)** to compile to JVM bytecode via Jasmin and view live `stdout` in the output box below.

### Right Pane — AI Assistant Chatbox
1. **Pick a Mode:** Choose one of the 5 modes from the top-right dropdown.
2. **Toggle `Auto-run`:** Keep **Auto-run** checked if you want verified AI-generated programs to execute automatically and display their JVM output.
3. **Ask in English:** Type your request in the bottom input box.
   - For **Debug & Fix** or **Explain Compiler Error**, the assistant automatically reads and compiles the code currently in your left editor.
   - When the assistant generates verified code, you will see a green **`Compiler Verified`** badge (along with the number of self-fix rounds) and a **Send Code to Editor** button to load it into the left editor in one click.

---

## How It Works Under the Hood

MiRustAssistant combines three layers to achieve high reliability on a custom language without relying on commercial LLM APIs:

1. **Fine-tuned Open-Source 3B Model (`Qwen2.5-Coder-3B-Instruct` + LoRA):** Trained on a compiler-verified MiRust dataset, raising first-try compilation (**Pass@1** on held-out tasks) from **60.0% → 96.0% (+36.0%)** and cutting syntax errors from 18 down to 1.
2. **Structure-Aware RAG:** Retrieves relevant rules and verified examples directly from MiRust's specification, grammar (`MiRust.g4`), runtime API (`io.java`), and `StaticError` definitions.
3. **Compiler-in-the-loop Self-Fix:** Runs `check_mirust()` / `run_mirust()` on generated code; if any error occurs, the failed code, compiler message, and matching `StaticError` rule are fed back for up to 3 automatic self-fix rounds.

---

## Running Locally (Optional)

Prerequisites: **Python 3.11+**, **Java 17+ (JRE/JDK)**, and an OpenAI-compatible LLM endpoint serving the model.

```bash
git clone https://github.com/pnxloi/MiRust.git
git clone https://github.com/pnxloi/MiRustAssistant.git

cd MiRustAssistant
cp .env.example .env   # Fill in LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL
pip install -r requirements.txt
python -m rag.ingest
streamlit run app/web.py
```

Run unit tests:
```bash
pytest -v
```

---

## FAQ & Known Limitations

- **Why does the first AI reply take ~30–60 seconds?**  
  The live playground runs on a Scale-to-Zero Serverless GPU. After idle periods, the first request wakes up the GPU container; subsequent requests respond in ~1–3 seconds.
- **What language should I prompt in?**  
  Use **English** prompts for the highest accuracy on the 3B model.
- **What happens if my MiRust program has an infinite loop?**  
  The JVM runner enforces a hard timeout (5 seconds) and terminates the process cleanly so the playground never hangs.
- **Scope:** Supports the MiRust v1.0 specification (`i32`, `f32`, `bool`, `string`, `void`, `[T; N]`, `struct`, `Box<T>`, `nil`, built-in `io` output functions).

---

## Contributing & Support

- **Bug Reports & Feature Requests:** Open an issue at [github.com/pnxloi/MiRustAssistant/issues](https://github.com/pnxloi/MiRustAssistant/issues).
- **Pull Requests:** Fork the repo, keep changes modular (SOLID & KISS), ensure `pytest -v` passes, and open a PR.

---

## Acknowledgments & License

- **MiRust Language & Compiler Framework:** Originating from the **Principles of Programming Languages (CO3005)** course ([pnxloi/MiRust](https://github.com/pnxloi/MiRust)).
- **Open-Source Technologies:** Built with [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct), [vLLM](https://github.com/vllm-project/vllm), [ChromaDB](https://www.trychroma.com/), and [Streamlit](https://streamlit.io/).
- **License:** MIT License.

---

## Changelog

- **v1.0.0** — Initial public release: 2-column Streamlit Web Playground, 5 verified AI assistant modes, structure-aware RAG, LoRA fine-tuned 3B model (**96.0% Pass@1**), and Compiler-in-the-loop Self-Fix.
