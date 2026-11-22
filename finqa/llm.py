"""Minimal Ollama client (works the same on your laptop and on Kaggle)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests


@dataclass
class Reply:
    text: str
    output_tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.seconds if self.seconds else 0.0


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", num_ctx: int = 8192,
                 temperature: float = 0.0, max_tokens: int = 512, timeout: int = 600):
        self.model = model
        self.host = host.rstrip("/")
        # num_ctx matters: Ollama's default context is small and silently cuts off long reports.
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_tokens, "seed": 0}
        self.timeout = timeout

    def chat(self, messages: list[dict], retries: int = 2) -> Reply:
        payload = {"model": self.model, "messages": messages, "stream": False, "options": self.options}
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                data = r.json()
                return Reply(
                    text=data.get("message", {}).get("content", ""),
                    output_tokens=int(data.get("eval_count", 0)),
                    seconds=int(data.get("eval_duration", 0)) / 1e9,
                )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Ollama request failed after {retries + 1} tries: {last_error}")
