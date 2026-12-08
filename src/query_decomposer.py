"""Phase 5: Lightweight LLM query decomposition for multi-hop biomedical questions."""

from __future__ import annotations

import json
import re
from typing import Optional

from src.config import settings
from src.llm_client import LLMClient

_DECOMPOSE_SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Given a complex scientific question, "
    "decide if it benefits from decomposition into 2-3 focused sub-questions for document retrieval. "
    "Return ONLY a JSON array of strings (2 to 3 concise sub-questions). "
    "If the question is already simple and single-hop, return a 1-element JSON array containing the original question."
)


def decompose_query(
    query: str,
    llm_client: Optional[LLMClient] = None,
    max_subquestions: int = 3,
) -> list[str]:
    """Break a complex biomedical question into focused sub-questions for multi-hop retrieval."""
    client = llm_client or LLMClient(
        model=(
            settings.ollama_decomposition_model
            if settings.llm_provider == "ollama"
            else settings.openai_model
        )
    )
    try:
        raw = client.chat(
            system_prompt=_DECOMPOSE_SYSTEM_PROMPT,
            user_prompt=f"Question: {query}",
            temperature=0.1,
            max_tokens=200,
        )
        parsed = _parse_json_list(raw)
        if parsed:
            deduped: list[str] = []
            seen: set[str] = set()
            for item in parsed:
                cleaned = item.strip()
                if cleaned and cleaned.lower() not in seen:
                    seen.add(cleaned.lower())
                    deduped.append(cleaned)
            if deduped:
                return deduped[:max_subquestions]
    except Exception:
        pass
    return [query]


def _parse_json_list(text: str) -> list[str]:
    """Extract a JSON list of strings from LLM output, tolerating markdown fences."""
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        if isinstance(data, list):
            return [str(x) for x in data if isinstance(x, (str, int, float)) and str(x).strip()]
    except json.JSONDecodeError:
        return []
    return []
