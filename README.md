# IT Helpdesk AI Assistant

An intelligent IT Helpdesk AI Assistant built with externalized policies, knowledge base retrieval, security guardrails, ticket management, caching, and an interactive Streamlit dashboard.

## Project Structure

- `config.json` — Categories, priorities, outcomes, thresholds, and policy rules
- `data/kb.json` — IT Helpdesk knowledge base articles
- `data/mock_db.json` — Mock employee directory and open tickets
- `security.py` — Input/KB sanitization and policy guardrails
- `tickets.py` — Ticket creation and deduplication
- `cache.py` — Response caching with TTL
- `agent.py` — Core LLM agent pipeline
- `storage.py` — Conversation and event persistence
- `eval.py` — Automated evaluation suite
- `app.py` — Streamlit chat and dashboard UI

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and configure your API credentials.

## Usage

*(To be updated as modules are implemented.)*
