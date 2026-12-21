"""
Minimal OpenAI-compatible HTTP client for vLLM (Serverless GPU Scale-to-Zero or local).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Protocol

import httpx

from app.config import settings


Message = Dict[str, str]


class LLMClient(Protocol):
    """Minimal LLM interface (Dependency Inversion for Orchestrator & tests)."""

    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        ...


class VLLMClient:
    """Calls `/v1/chat/completions` on a vLLM server with cold-start retry support."""

    _RETRYABLE_STATUS = {408, 429, 502, 503, 504}

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model = model or settings.llm_model
        self.timeout = settings.llm_timeout if timeout is None else timeout
        self.max_retries = max_retries

    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)

                if resp.status_code in self._RETRYABLE_STATUS and attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue

                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.HTTPStatusError) as err:
                last_err = err
                if attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"LLM request failed after {attempt + 1} attempt(s): {err}") from err

        raise RuntimeError(f"LLM request failed: {last_err}")
