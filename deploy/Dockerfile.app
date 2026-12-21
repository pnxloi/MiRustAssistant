# Dockerfile for MiRustAssistant Web Playground + MiRust JVM Compiler
# Build from the parent directory containing both MiRust/ and MiRustAssistant/:
#   docker build -f MiRustAssistant/deploy/Dockerfile.app -t mirust-assistant .
# Run:
#   docker run -p 8501:8501 -e LLM_BASE_URL=https://<your-vllm-endpoint>/v1 mirust-assistant

FROM python:3.11-slim

# Install Java 17 JRE (required for ANTLR4 generation, Jasmin assembly, and JVM execution)
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Explicit JAVA_HOME for container reliability
ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
ENV MIRUST_PATH=/workspace/MiRust
ENV COMPILER_TIMEOUT=5.0

WORKDIR /workspace

# Copy both repositories
COPY MiRust /workspace/MiRust
COPY MiRustAssistant /workspace/MiRustAssistant

# Install dependencies & generate MiRust ANTLR4 Lexer/Parser
RUN pip install --no-cache-dir -r /workspace/MiRustAssistant/requirements.txt antlr4-tools && \
    cd /workspace/MiRust && \
    ANTLR4_TOOLS_ANTLR_VERSION=4.13.2 python src/run.py gen

# Build the structured RAG Knowledge Base index
WORKDIR /workspace/MiRustAssistant
RUN python -m rag.ingest

EXPOSE 8501

CMD ["streamlit", "run", "app/web.py", "--server.address=0.0.0.0", "--server.port=8501"]
