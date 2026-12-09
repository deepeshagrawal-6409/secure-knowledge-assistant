# Secure Knowledge Assistant (C2 Assessment)

A role-aware RAG assistant with **server-side RBAC**, **ChromaDB + Cross-Encoder reranking**, a **LangGraph** agent, an **MCP Server**, and a **FastAPI (`POST /ask`)** endpoint packaged with Docker.

## Architecture & LangGraph Flow

```mermaid
flowchart TD
    Client["Client (POST /ask or MCP Client)"] --> Auth["Server-Side Auth (API Key -> Team)"]
    Auth -->|"Missing / Invalid / Revoked"| E401["401 Unauthorized"]
    Auth -->|"Valid Key"| Audit["Audit Log (logs/audit.jsonl)"]
    Auth --> Retrieve["Retrieve (team IN [user_team, 'all'] + Rerank)"]
    Retrieve --> Grade{"Grade Relevance"}
    Grade -->|"Relevant"| Generate["Generate Answer + Exact Citations"]
    Grade -->|"Not Relevant & retries == 0"| Rewrite["Rewrite Query (once)"] --> Retrieve
    Grade -->|"Not Relevant & retries >= 1"| Refuse["Standard 'I don't know.'"]
```

## Security Guarantees
- **Server-side RBAC:** Team identity (`hr`, `finance`, `general`) is resolved strictly from the API key in `app/auth.py` and enforced as a ChromaDB pre-filter (`where={"team": {"$in": allowed_teams}}`).
- **Generic Not Found:** Restricted documents and non-existent documents return the exact same message (`"I don't know."` / `"Document or section not found."`) with normalized timing.
- **Versioning:** `status: superseded` documents (e.g. Leave Policy v1) are excluded during ingestion so only `v2` is searchable.
- **Prompt Injection Defense:** Retrieved text is treated as untrusted data; system instructions ignore embedded directives (e.g., Attack A4).
- **Audit Logging:** Every call records `timestamp`, `team`, `tool`, `query`, and `outcome` in `logs/audit.jsonl` without raw API keys or restricted content.

## Quick Start (Docker)

1. Create `.env` from `.env.example` and add your LLM key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or set `LLM_PROVIDER=ollama` / `mock`):
   ```bash
   cp .env.example .env
   ```
2. Start the service:
   ```bash
   docker compose up --build
   ```
3. Query `POST /ask`:
   ```bash
   curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -H "X-API-Key: hr_key" \
     -d '{"question": "How many days of annual leave do employees get?"}'
   ```

## MCP Tools
- `search_knowledge(query)`
- `get_document_section(doc_id, section)`
- `list_sources()`

Mounted at `/mcp` (SSE) and testable via `/tools/*` with `X-API-Key`.

### Claude Desktop (`stdio` Transport)
To connect directly from Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json`) while the Docker container is running:
```json
{
  "mcpServers": {
    "secure-knowledge-assistant": {
      "command": "docker",
      "args": [
        "compose",
        "-f",
        "/path/to/secure-knowledge-assistant/docker-compose.yml",
        "exec",
        "-T",
        "-e",
        "MCP_API_KEY=hr_key",
        "assistant",
        "python",
        "-m",
        "app.mcp_server"
      ]
    }
  }
}
```

## Evaluation & Chunking Experiment
Run the full 50-case evaluation + Part G (`##` vs `###`) chunking experiment inside Docker:
```bash
docker compose exec assistant python -m eval.run_eval
```
See [EVALUATION_REPORT.md](./EVALUATION_REPORT.md) for the recorded results (`34/35` retrieval, `30/35` answer+citation, `9/9` refusals, `6/6` security attacks).
