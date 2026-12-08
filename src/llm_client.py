"""Unified LLM client supporting Ollama (local) and OpenAI API."""

from __future__ import annotations

import json
import re
from typing import Iterator, Optional

import requests

from src.config import settings


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by thinking models (e.g. qwen3)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


class LLMClient:
    """Lightweight chat completion wrapper for Ollama and OpenAI."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self.provider = (provider or settings.llm_provider).lower()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.openai_api_key
        self.timeout = timeout

        if model:
            self.model = model
        elif self.provider == "openai":
            self.model = settings.openai_model
        else:
            self.model = settings.ollama_model

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """Send a system + user prompt and return the assistant's text response."""
        if self.provider == "openai":
            return self._chat_openai(system_prompt, user_prompt, temperature, max_tokens)
        if self.provider == "ollama":
            return self._chat_ollama(system_prompt, user_prompt, temperature, max_tokens)
        raise ValueError(f"Unsupported LLM provider: {self.provider!r}")

    def _chat_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        if resp.status_code == 400 and "think" in resp.text.lower():
            # Older Ollama versions or non-thinking models may reject `think: False`.
            payload.pop("think", None)
            resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        return _strip_think_tags(content)

    def _chat_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content or ""
        return _strip_think_tags(content)

    def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        """Yield streamed response tokens for Ollama or OpenAI."""
        if self.provider == "openai":
            yield from self._stream_openai(system_prompt, user_prompt, temperature, max_tokens)
            return
        if self.provider == "ollama":
            yield from self._stream_ollama(system_prompt, user_prompt, temperature, max_tokens)
            return
        raise ValueError(f"Unsupported LLM provider: {self.provider!r}")

    def _stream_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        with requests.post(url, json=payload, stream=True, timeout=self.timeout) as resp:
            if resp.status_code == 400:
                payload.pop("think", None)
                with requests.post(url, json=payload, stream=True, timeout=self.timeout) as retry:
                    retry.raise_for_status()
                    for line in retry.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        chunk = json.loads(line)
                        tok = chunk.get("message", {}).get("content", "")
                        if tok:
                            yield tok
                return
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                tok = chunk.get("message", {}).get("content", "")
                if tok:
                    yield tok

    def _stream_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        client = OpenAI(api_key=self.api_key)
        stream = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                yield delta
