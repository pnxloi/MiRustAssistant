# Dockerfile for MiRustAssistant Web Playground + MiRust JVM Compiler (Render-ready)
# Build context: MiRustAssistant repository root
# Optional build arg if MiRust repo is private: GITHUB_TOKEN

FROM python:3.11-slim

# Install Java JRE + git (for cloning MiRust compiler repo during build)
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    git \
    && rm -rf /var/lib/apt/lists/*

# Explicit JAVA_HOME for container reliability
ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/MiRustAssistant
ENV MIRUST_PATH=/workspace/MiRust
ENV COMPILER_TIMEOUT=5.0
ENV PORT=8501

WORKDIR /workspace

# Copy MiRustAssistant repo (build context)
COPY . /workspace/MiRustAssistant

# Clone companion MiRust compiler repo (supports public or private via GITHUB_TOKEN build arg)
ARG GITHUB_TOKEN=""
RUN if [ -n "$GITHUB_TOKEN" ]; then \
        git clone --depth 1 "https://pnxloi:${GITHUB_TOKEN}@github.com/pnxloi/MiRust.git" /workspace/MiRust; \
    else \
        git clone --depth 1 "https://github.com/pnxloi/MiRust.git" /workspace/MiRust; \
    fi

# Install Python dependencies & generate MiRust ANTLR4 Lexer/Parser
RUN pip install --no-cache-dir -r /workspace/MiRustAssistant/requirements.txt antlr4-tools && \
    cd /workspace/MiRust && \
    ANTLR4_TOOLS_ANTLR_VERSION=4.13.2 python src/run.py gen

# Build structured RAG Knowledge Base index (set RAG_USE_VECTOR=false for 512MB RAM free tiers)
WORKDIR /workspace/MiRustAssistant
ARG RAG_USE_VECTOR=false
ENV RAG_USE_VECTOR=${RAG_USE_VECTOR}
RUN python -m rag.ingest

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app/web.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
