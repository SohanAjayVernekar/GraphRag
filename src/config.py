"""Centralized configuration for GraphRAG for Scientific Literature."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_env(key: str, default: str = "") -> str:
    """Read from OS environment first, then Streamlit secrets (for cloud deployment)."""
    val = os.getenv(key)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


_LLM_PROVIDER = _get_env("LLM_PROVIDER", "ollama_cloud").lower()
_DEFAULT_OLLAMA_URL = "https://ollama.com" if _LLM_PROVIDER == "ollama_cloud" else "http://localhost:11434"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables or Streamlit secrets."""

    # Directories
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    # Neo4j
    neo4j_uri: str = _get_env("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = _get_env("NEO4J_USER", "neo4j")
    neo4j_password: str = _get_env("NEO4J_PASSWORD", "graphrag123")
    neo4j_database: str = _get_env("NEO4J_DATABASE", "neo4j")

    # Embeddings
    embedding_model: str = _get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embedding_dim: int = int(_get_env("EMBEDDING_DIM", "384"))

    # LLM (supports "groq", "gemini", "openrouter", "ollama_cloud", "ollama", or "openai")
    llm_provider: str = _LLM_PROVIDER
    ollama_base_url: str = _get_env("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_URL)
    ollama_api_key: str = _get_env("OLLAMA_API_KEY", "")
    ollama_model: str = _get_env("OLLAMA_MODEL", "qwen3:8b")
    ollama_decomposition_model: str = _get_env("OLLAMA_DECOMPOSITION_MODEL", "qwen3:8b")
    openai_api_key: str = _get_env("OPENAI_API_KEY", "")
    openai_base_url: str = _get_env("OPENAI_BASE_URL", "")
    openai_model: str = _get_env("OPENAI_MODEL", "gpt-4o-mini")
    groq_api_key: str = _get_env("GROQ_API_KEY", "")
    groq_model: str = _get_env("GROQ_MODEL", "llama-3.3-70b-versatile")
    gemini_api_key: str = _get_env("GEMINI_API_KEY", "")
    gemini_model: str = _get_env("GEMINI_MODEL", "gemini-2.5-flash")
    openrouter_api_key: str = _get_env("OPENROUTER_API_KEY", "")
    openrouter_model: str = _get_env("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

    # Pipeline parameters
    num_abstracts: int = int(_get_env("NUM_ABSTRACTS", "5000"))
    eval_num_questions: int = int(_get_env("EVAL_NUM_QUESTIONS", "200"))
    similarity_threshold: float = float(_get_env("SIMILARITY_THRESHOLD", "0.85"))
    vector_index_name: str = "chunk_embedding"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.outputs_dir.mkdir(parents=True, exist_ok=True)
