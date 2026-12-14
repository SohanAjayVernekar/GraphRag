# Contributing to GraphRAG (PubGraph 3D)

Thank you for your interest in contributing to **GraphRAG (PubGraph 3D)**! Contributions from AI/ML engineers, biomedical researchers, students, and developers of all experience levels are welcome.

---

## Ways to Contribute

- **Bug Reports**: Report reproducible bugs using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md).
- **Feature Proposals**: Suggest new retrieval algorithms, biomedical NER improvements, Cypher lab templates, or UI enhancements via the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.md).
- **Code Contributions**: Submit focused pull requests with tests and clear descriptions.
- **Documentation & Benchmarks**: Improve setup guides, add architecture notes, or contribute reproducible evaluation runs.

---

## Development Setup

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/<your-username>/GraphRag.git
   cd GraphRag
   ```
2. **Create a Python 3.11 virtual environment** and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # Linux / macOS:      source .venv/bin/activate
   pip install -r requirements.txt
   pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
   ```
3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Never commit `.env` or any real API keys/passwords.
4. **Start Neo4j** (required for integration or UI testing):
   ```bash
   docker compose up -d
   ```

---

## Pull Request Workflow

1. Create a feature or fix branch from `main`:
   ```bash
   git checkout -b feat/short-descriptive-name
   ```
2. Make focused, minimal changes following the existing codebase style (type annotations, clean docstrings, `from __future__ import annotations`).
3. Run the unit test suite and syntax checks before submitting:
   ```bash
   pytest -q
   python -m py_compile app.py chunker.py graph_builder.py rag_pipeline.py evaluate.py
   ```
4. Open a pull request against `main` using the [Pull Request template](.github/PULL_REQUEST_TEMPLATE.md).

---

## Beginner-Friendly Contribution Ideas

- Add domain-specific patterns and unit tests in `src/entity_typer.py` and `tests/test_pipeline.py`.
- Add read-only biomedical Cypher presets to the **Cypher Graph Lab** in `app.py`.
- Add unit tests for `src/llm_client.py` (mocked HTTP responses) and `src/gds_reranker.py`.
- Improve cross-platform documentation or add verified UI screenshots under `docs/assets/screenshots/`.

---

## Code of Conduct

All participants are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).
