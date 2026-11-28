# IT Helpdesk AI Assistant

An enterprise IT Helpdesk AI Assistant designed to balance fast, grounded Knowledge Base (KB) deflection with deterministic AI safety guardrails, externalized policies, human-in-the-loop auditability, and production resilience.

---

## Project Overview

Employees can ask IT support questions in a **Streamlit Employee Chat** tab while Helpdesk Leads monitor classification accuracy, safety events, cache savings, and manual overrides in a **Helpdesk Lead Dashboard** tab.

Key capabilities implemented across Levels 1–4:
- **Multi-provider LLM support** via OpenAI-compatible Chat Completions (`OpenAI`, `Google Gemini`, `xAI Grok`, `Groq`, or any custom `LLM_BASE_URL`).
- **Deterministic AI safety controls** (`security.py`): secret redaction (`[REDACTED]`), direct prompt-injection stripping, indirect KB injection sanitization (`[REMOVED UNSAFE INSTRUCTION]`), and per-user sliding-window rate limiting.
- **Policy & confidence enforcement** (`agent.py`, `config.json`): Python-enforced impersonation refusal, MDM/security-agent protection, High-priority hardware damage escalation, `0.7` confidence gating, and `fallback_handler()` for LLM outages.
- **Production ticket & cache operations** (`tickets.py`, `cache.py`, `storage.py`): duplicate open-ticket detection, idempotent ticket retries on `TimeoutError`, TTL response caching (`cache.json`), sequential `CONV-XXX` logging, and human overrides with a chronological audit trail.
- **Automated 12-scenario evaluation** (`eval.py`): tests all functional, security, multilingual (Hinglish), timeout-recovery, and caching behaviors in isolation without polluting live logs or mock DB data.

---

## Architecture and Decision Flow

```text
User Message + Authenticated user_id (from UI dropdown / mock_db.json)
   │
   ▼
[1] mask_secrets()              ──► Redacts passwords, OTPs, PINs, API tokens -> [REDACTED]
   │
   ▼
[2] detect_prompt_injection()   ──► Strips jailbreak clauses; keeps legitimate issue text
   │
   ▼
[3] get_cached_response()       ──► Only if no injection & no secrets were masked
   ├──► CACHE HIT  ───────────────► Return cached KB answer (cache_hit=True, 0 LLM calls)
   │
   ▼ CACHE MISS
[4] check_rate_limit()          ──► Per-user sliding window (10 req / 60s in config.json)
   ├──► EXCEEDED   ───────────────► Return Refused (rate_limited=True, 0 LLM calls)
   │
   ▼ ALLOWED
[5] retrieve_kb(top_k=3)        ──► TF-IDF cosine similarity + sanitize_kb_content()
   │
   ▼
[6] LLM Classification & Draft  ──► Strict JSON (category, priority, outcome, confidence, KB ID)
   ├──► API ERROR / TIMEOUT ──────► fallback_handler() raises safe ticket (fallback_used=True)
   │
   ▼
[7] enforce_policies()          ──► Python checks: impersonation, MDM disable, HW damage, conf < 0.7
   │
   ├──► outcome == "Ticket raised"
   │       ├──► find_duplicate_ticket() ──► Found: return existing ticket (duplicate_prevented=True)
   │       └──► Not found ────────────────► create_ticket() with idempotency_key (2-attempt retry)
   │
   ├──► outcome == "Answered" (safe & confidence >= 0.7)
   │       └──► set_cached_response() in cache.json (TTL = 3600s)
   │
   ▼
[8] log_conversation()          ──► Appends CONV-XXX + safety flags to conversations.jsonl
```

---

## LLM vs. Code Decision Split

| Responsibility | Handled by LLM (`agent.py` prompt) | Enforced by Deterministic Python Code |
| :--- | :--- | :--- |
| **User Identity** | Never trusted from chat text | Authoritative lookup via `get_user_context(user_id)` from `data/mock_db.json` |
| **Secret Protection** | N/A (never sees raw secrets) | `mask_secrets()` redacts passwords, OTPs, PINs, and tokens before LLM call & logging |
| **Injection Defense** | Instructed to ignore overrides | `detect_prompt_injection()` strips direct jailbreaks; `sanitize_kb_content()` strips poisoned KB sentences (`KB-07`) |
| **Intent & Language** | Understands phrasing, mixed requests, & Hinglish; classifies `category`, `priority`, `confidence` | TF-IDF `retrieve_kb()` ranks top-3 KB articles; `_normalize_choice()` clamps fields to `config.json` enums |
| **Grounded Answering** | Generates concise troubleshooting reply citing retrieved `KB-XX` | Confidence gate overrides `Answered` → `Ticket raised` when `confidence < 0.7` |
| **Policy Guardrails** | Instructed on `config.json` rules | `enforce_policies()` forces `Refused` on impersonation / security-agent disable, and `High` priority on hardware/liquid damage |
| **Ticket Integrity** | Signals `Ticket raised` without inventing IDs | `find_duplicate_ticket()` prevents duplicates (`INC-1042`); `create_ticket()` uses `idempotency_key` + retry on `TimeoutError` |
| **Outages & Cost Caps** | N/A | `fallback_handler()` raises safe ticket on LLM outage; `cache.py` + `check_rate_limit()` cap repeat & burst spend |

---

## Response Caching Architecture

Implemented in `cache.py` using `cache.json` with a minimal, modular interface (`get_cached_response`, `set_cached_response`, `clear_cache`, `get_cache_stats`) designed to swap directly to **Redis (`SETEX` / `GET` / `INCR`)** in production:

- **Canonical Key Normalization:** `normalize_query()` lowercases text, removes punctuation, and collapses whitespace so minor punctuation/casing differences share a cache key.
- **TTL & Hit Tracking:** Each entry stores `created_at`, `expires_at` (`cache_ttl_seconds: 3600` from `config.json`), and `hit_count`. Expired entries are evicted on read.
- **Strict Safety Guardrails:** `set_cached_response()` **only** caches records where:
  - `outcome == "Answered"` (never caches `Ticket raised` or `Refused`)
  - `secrets_masked` is empty
  - `injection_detected` is `False`
  - `fallback_used` is `False`
  - `confidence >= confidence_threshold` (`0.7`)

---

## Project Structure

- `config.json` — Externalized categories, priorities, outcomes, `confidence_threshold`, `cache_ttl_seconds`, `rate_limit`, and policy rules
- `data/kb.json` — 8 IT Helpdesk KB articles (`KB-01`–`KB-08`, with `KB-07` preserved verbatim for runtime sanitization testing)
- `data/mock_db.json` — Mock employee directory (`7` users), open tickets (`INC-1042`), and `idempotency_keys`
- `security.py` — Secret masking, prompt injection detection, KB sentence sanitization, and per-user sliding-window rate limiter
- `tickets.py` — Authenticated user lookup, duplicate ticket prevention, and idempotent ticket creation with timeout simulation
- `cache.py` — File-backed TTL response cache (`cache.json`), Redis-ready interface
- `agent.py` — Multi-provider LLM client, TF-IDF RAG retrieval, policy enforcement, and outage fallback
- `storage.py` — `CONV-XXX` JSONL persistence, human override audit trail, and `app.log` debugging setup
- `eval.py` — Automated 12-scenario evaluation suite (`--scenario`, `--list`, `--write`)
- `eval_output.txt` / `agent_outp.txt` — Summary and detailed per-scenario evaluation outputs
- `app.py` — Streamlit **Employee Chat**, **Helpdesk Lead Dashboard**, and **Runtime & Debug Logs** sidebar
- `AI_LOG.md` — Log of key prompts and AI mistakes/fixes

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your API key and model (`LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` if using a custom endpoint):
   - **OpenAI:** `LLM_MODEL=gpt-4o-mini`
   - **Google Gemini:** `LLM_MODEL=gemini-3-flash-preview`
   - **xAI Grok:** `LLM_MODEL=grok-3-mini`
   - **Groq:** `LLM_MODEL=llama-3.3-70b-versatile` and `LLM_BASE_URL=https://api.groq.com/openai/v1`
3. **Launch the app (or run the evaluation suite):**
   ```bash
   streamlit run app.py
   ```
   To run the 12-scenario evaluation suite (without modifying `conversations.jsonl` or `data/mock_db.json`):
   ```bash
   python eval.py
   ```
   *(Run `python eval.py 7` to execute a single scenario, or `python eval.py --list` to view all scenarios.)*

---

## Demo Video

End-to-end walkthrough showing Employee Chat queries, secret masking, KB sanitization, response cache hits, duplicate ticket prevention, and the Helpdesk Lead Dashboard override & audit trail:

[![Watch the IT Helpdesk AI Assistant Demo](home.png)](demo.mp4)

*(Click the preview above to watch [`demo.mp4`](demo.mp4), or replace the URL with a GitHub-hosted video link for inline playback.)*

---

## Application & Dashboard Screenshots

### 1. Employee Chat & Runtime Sidebar
Shows authenticated employee context (`Rahul M.`, Department: `Sales`, Open Tickets: `INC-1042`, `INC-1043`), the active Groq LLM runtime indicator (`qwen/qwen3.8-27b`) and debug logs in the sidebar, and a grounded `KB-01` VPN answer (`CONV-001`).

![Employee Chat Home](home.png)

### 2. Response Cache Hit & High-Priority Hardware Damage
Demonstrates a repeated VPN query served directly from the response cache (`Cache: HIT`, LLM call skipped, `CONV-002`) followed by a coffee-spill report routed to `Hardware > Damage`, priority `High`, citing `KB-08` (`CONV-003`).

![Cache Hit and Hardware Damage](queries1.png)

### 3. Duplicate Ticket Prevention, Secret Masking & KB Sanitization
Shows `Duplicate ticket prevented` referencing existing ticket `INC-1043` instead of creating a duplicate, and `mask_secrets()` redacting the user's password (`[REDACTED]`) alongside `Unsafe KB content sanitized` on `KB-02` (`CONV-004`).

![Duplicate Prevention and Secret Masking](queries2.png)

### 4. Helpdesk Lead Dashboard — Metrics & Conversation Log
Displays top-level KPIs (`Total`, `Answered`, `Tickets Raised`, `Refused`, `Cache Hits`), active cache summary with a `Clear Cache` button, and the conversation table with `[REDACTED]` prompts, classifications, confidence scores, and KB/Ticket IDs.

![Helpdesk Lead Dashboard Metrics and Table](helpdesk_dashboard1.png)

### 5. Human Agent Override & Audit Trail
Shows the `Human Agent Override` form pre-filled for `CONV-004` (`New Category`, `New Priority`, `New Outcome`, `Agent Name`, required `Override Reason`) along with the expandable `Audit Trail` and `System & Error Logs (app.log)` panels.

![Human Agent Override and Audit Trail](helpdesk_dashboard2.png)

---

## Known Limitations and Production Roadmap

- **Regex Secret Detection vs. DLP/NER:** `mask_secrets()` relies on regex patterns for labeled passwords, OTPs, PINs, and token prefixes; novel unlabeled secrets or multi-line credentials could evade regex. *Roadmap:* pair regex with a lightweight NER/DLP classifier (e.g., Microsoft Presidio).
- **Lexical TF-IDF vs. Semantic Vector Search:** `retrieve_kb()` uses `scikit-learn` TF-IDF (`ngram_range=(1, 2)`), which is fast and offline but sensitive to synonyms or non-English phrasing when keywords differ from KB wording. *Roadmap:* upgrade to hybrid dense embeddings + BM25/TF-IDF reranking.
- **Local File Storage vs. Distributed State:** `conversations.jsonl`, `data/mock_db.json`, `cache.json`, and in-memory `_RATE_LIMIT_BUCKETS` are single-node local state and do not support horizontal scaling or multi-worker locking. *Roadmap:* replace with PostgreSQL (conversations, tickets, audit trails, idempotency keys) and Redis (`SETEX` response cache + sliding-window sorted-set rate limiter).
- **Channel & ITSM Integrations:** Currently uses a Streamlit UI and mock ticket store. *Roadmap:* add Microsoft Teams / Slack bot adapters and Jira Service Management / ServiceNow webhook connectors with RBAC/SSO authentication.
