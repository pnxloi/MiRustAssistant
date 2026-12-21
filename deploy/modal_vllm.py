"""
Modal Serverless GPU (Scale-to-Zero) deployment for the fine-tuned MiRust 3B model via vLLM.

Upload your merged `.safetensors` folder (from Google Drive `merged_model/`) into a Modal Volume:
    modal volume create mirust-model-vol
    modal volume put mirust-model-vol /path/to/merged_model /model

Then deploy:
    modal deploy deploy/modal_vllm.py

Modal prints an HTTPS URL (`https://<workspace>--mirust-vllm-serve.modal.run`).
Set `LLM_BASE_URL=https://<workspace>--mirust-vllm-serve.modal.run/v1` in `.env`
(or paste it into the Streamlit Playground sidebar).
"""

from __future__ import annotations

import os
import subprocess
import modal


MODEL_VOLUME_NAME = "mirust-model-vol"
MODEL_DIR = "/models/model"
SERVED_MODEL_NAME = "mirust-qwen2.5-coder-3b"

app = modal.App("mirust-vllm")
model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.6.4", "huggingface_hub>=0.26.0")
)


@app.function(
    image=vllm_image,
    gpu="T4",
    max_containers=1,          # Hard cap: never scale beyond 1 T4 GPU
    volumes={"/models": model_volume},
    secrets=[modal.Secret.from_name("mirust-vllm-secret")],
    scaledown_window=120,      # Scale to 0 after 2 minutes of inactivity
    timeout=600,
)
@modal.web_server(port=8000, startup_timeout=300)
def serve() -> None:
    api_key = os.environ["VLLM_API_KEY"]
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_DIR,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--api-key",
        api_key,
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    subprocess.Popen(cmd)
