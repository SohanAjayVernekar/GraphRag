# Security Policy

## Supported Versions

Security updates and fixes are applied to the active `main` branch of `SohanAjayVernekar/GraphRag`.

| Branch | Supported |
|---|---|
| `main` | Yes |

## Security Best Practices for Deployments

When running or deploying **GraphRAG (PubGraph 3D)**, please follow these precautions:

1. **Never commit secrets**: Keep API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `OPENAI_API_KEY`) and database passwords (`NEO4J_PASSWORD`) strictly inside `.env` (git-ignored) or your hosting platform's secret manager (e.g., Streamlit Community Cloud Secrets).
2. **Change default credentials**: Override default `NEO4J_PASSWORD`, `APP_USERNAME`, and `APP_PASSWORD` before exposing any instance on a public network.
3. **Cypher Graph Lab**: The built-in Cypher playground enforces a read-only keyword blocklist (`DELETE`, `DETACH`, `CREATE`, `MERGE`, `SET`, `REMOVE`, `DROP`, `LOAD CSV`). For public production deployments, additionally connect with a read-only Neo4j database role.
4. **Uploaded PDFs**: Only ingest trusted PDF/TXT documents when running in shared environments.

## Reporting a Vulnerability

If you discover a security vulnerability:

- **Do not** open a public GitHub issue containing exploit details or exposed credentials.
- Use GitHub's **Private Vulnerability Reporting** (Security tab $\rightarrow$ *Report a vulnerability*) on `SohanAjayVernekar/GraphRag` if enabled, or contact the repository maintainer directly.
- Include reproduction steps, affected files, and potential impact. We will acknowledge receipt and work toward a timely fix.
