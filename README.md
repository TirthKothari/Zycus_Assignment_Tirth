# IT Helpdesk AI Assistant

An intelligent IT Helpdesk AI Assistant built with externalized policies, knowledge base retrieval, security guardrails, ticket management, caching, and an interactive Streamlit dashboard.

## Project Structure

- `config.json` — Categories, priorities, outcomes, thresholds, and policy rules
- `data/kb.json` — IT Helpdesk knowledge base articles
- `data/mock_db.json` — Mock employee directory and open tickets
- `security.py` — Input/KB sanitization, secret masking, prompt injection defense, and per-user sliding-window rate limiting (swappable to Redis in production)
- `tickets.py` — Ticket creation, duplicate prevention, and idempotent retries
- `cache.py` — File-backed response cache with TTL (`cache.json`), designed with a minimal `get_cached_response` / `set_cached_response` / `clear_cache` interface that swaps cleanly to Redis (`SETEX`) in production
- `agent.py` — Core LLM agent pipeline with RAG retrieval, policy enforcement, and fallback
- `storage.py` — Conversation logging, override audit trail, and debug logging
- `eval.py` — Automated 12-scenario evaluation suite
- `app.py` — Streamlit chat and Helpdesk Lead Dashboard UI

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set `LLM_API_KEY` and `LLM_MODEL` for your chosen provider:
   - **OpenAI:** `LLM_MODEL=gpt-4o-mini`
   - **Google Gemini:** `LLM_MODEL=gemini-3-flash-preview` (auto-routes to Gemini's OpenAI-compatible endpoint)
   - **xAI Grok:** `LLM_MODEL=grok-3-mini` (auto-routes to `https://api.x.ai/v1`)
   - **Other OpenAI-compatible providers:** set `LLM_BASE_URL` (and optionally `LLM_PROVIDER`) in `.env`.

## Usage

*(To be updated as modules are implemented.)*
