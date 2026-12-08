"""Unified LLM client supporting Groq, Gemini, OpenRouter, Ollama Cloud, Ollama (local), and OpenAI."""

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


OPENAI_COMPAT_PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key", "groq_model", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key", "gemini_model", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter_api_key", "openrouter_model", "OPENROUTER_API_KEY"),
}


class LLMClient:
    """Lightweight chat completion wrapper for free cloud APIs, Ollama, and OpenAI."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self.provider = (provider or settings.llm_provider).lower()
        self.timeout = timeout

        if self.provider in OPENAI_COMPAT_PROVIDERS:
            default_compat_url, key_attr, model_attr, _ = OPENAI_COMPAT_PROVIDERS[self.provider]
            self.base_url = (base_url or default_compat_url).rstrip("/")
            self.api_key = api_key if api_key is not None else getattr(settings, key_attr)
            self.model = model or getattr(settings, model_attr)
        elif self.provider == "openai":
            self.base_url = (base_url or settings.openai_base_url).rstrip("/")
            self.api_key = api_key if api_key is not None else settings.openai_api_key
            self.model = model or settings.openai_model
        else:
            default_url = (
                "https://ollama.com"
                if self.provider == "ollama_cloud" and not base_url and "localhost" in settings.ollama_base_url
                else settings.ollama_base_url
            )
            self.base_url = (base_url or default_url).rstrip("/")
            self.api_key = api_key if api_key is not None else settings.ollama_api_key
            self.model = model or settings.ollama_model

    def _openai_client(self):
        from openai import OpenAI

        if not self.api_key:
            env_name = OPENAI_COMPAT_PROVIDERS.get(self.provider, ("", "", "", "OPENAI_API_KEY"))[3]
            raise RuntimeError(f"{env_name} is not set.")
        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return OpenAI(**kwargs)

    def _ollama_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.provider == "ollama_cloud" or "ollama.com" in self.base_url:
            raise RuntimeError(
                "OLLAMA_API_KEY is not set. Create an API key at https://ollama.com/settings/keys and set OLLAMA_API_KEY in .env or Streamlit secrets."
            )
        return headers

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """Send a system + user prompt and return the assistant's text response."""
        if self.provider == "openai" or self.provider in OPENAI_COMPAT_PROVIDERS:
            return self._chat_openai(system_prompt, user_prompt, temperature, max_tokens)
        if self.provider in ("ollama", "ollama_cloud"):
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
        headers = self._ollama_headers()
        resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        if resp.status_code == 400 and "think" in resp.text.lower():
            # Older Ollama versions or non-thinking models may reject `think: False`.
            payload.pop("think", None)
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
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
        client = self._openai_client()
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
        if self.provider == "openai" or self.provider in OPENAI_COMPAT_PROVIDERS:
            yield from self._stream_openai(system_prompt, user_prompt, temperature, max_tokens)
            return
        if self.provider in ("ollama", "ollama_cloud"):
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
        headers = self._ollama_headers()
        with requests.post(url, json=payload, headers=headers, stream=True, timeout=self.timeout) as resp:
            if resp.status_code == 400:
                payload.pop("think", None)
                with requests.post(url, json=payload, headers=headers, stream=True, timeout=self.timeout) as retry:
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
        client = self._openai_client()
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
