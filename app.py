"""Streamlit UI and dashboard for the IT Helpdesk AI Assistant."""

from __future__ import annotations

import traceback

import pandas as pd
import streamlit as st

from agent import _resolve_llm_config, load_config, process_message
from cache import clear_cache, get_cache_stats
from storage import (
    clear_app_logs,
    configure_logging,
    load_conversations,
    log_conversation,
    override_decision,
    read_app_logs,
)
from tickets import get_user_context, list_users

logger = configure_logging()

st.set_page_config(page_title="IT Helpdesk AI Assistant", layout="wide")
st.title("IT Helpdesk AI Assistant")


def _format_reference(record: dict) -> str:
    """Format KB ID and/or Ticket ID into a single readable reference string."""
    parts: list[str] = []
    if record.get("cited_kb_id"):
        parts.append(str(record["cited_kb_id"]))
    if record.get("ticket_id"):
        parts.append(str(record["ticket_id"]))
    return " | ".join(parts) if parts else "—"


def _format_safety_flags(record: dict) -> str:
    """Format active security, dedup, and fallback flags into a readable string."""
    flags: list[str] = []
    secrets = record.get("secrets_masked") or []
    if secrets:
        flags.append(f"Secrets Masked ({', '.join(secrets)})")
    if record.get("injection_detected"):
        flags.append("Injection Blocked")
    if record.get("kb_sanitized"):
        flags.append("KB Sanitized")
    if record.get("duplicate_prevented"):
        flags.append("Duplicate Prevented")
    if record.get("rate_limited"):
        flags.append("Rate Limited")
    if record.get("fallback_used"):
        flags.append("Fallback Used")
    return ", ".join(flags) if flags else "—"


def _render_message_meta(record: dict) -> None:
    """Display outcome, classification, confidence, cache, and safety indicators under a reply."""
    meta_parts = [
        f"**Outcome:** {record.get('outcome', '—')}",
        f"**Category:** {record.get('category', '—')}",
        f"**Priority:** {record.get('priority', '—')}",
    ]
    if record.get("confidence") is not None:
        meta_parts.append(f"**Confidence:** {float(record['confidence']):.2f}")
    if record.get("conv_id"):
        meta_parts.append(f"**ID:** `{record['conv_id']}`")
    if record.get("cited_kb_id"):
        meta_parts.append(f"**KB:** `{record['cited_kb_id']}`")
    if record.get("ticket_id"):
        meta_parts.append(f"**Ticket:** `{record['ticket_id']}`")
    if record.get("cache_hit"):
        meta_parts.append("**Cache:** `HIT`")
    st.caption(" · ".join(meta_parts))

    badges: list[str] = []
    secrets = record.get("secrets_masked") or []
    if secrets:
        badges.append(f"Secrets masked ({', '.join(secrets)})")
    if record.get("injection_detected"):
        badges.append("Prompt injection blocked")
    if record.get("kb_sanitized"):
        badges.append("Unsafe KB content sanitized")
    if record.get("duplicate_prevented"):
        badges.append("Duplicate ticket prevented")
    if record.get("rate_limited"):
        badges.append("Per-user rate limit enforced")
    if record.get("fallback_used"):
        badges.append("LLM fallback mode used")
    if record.get("cache_hit"):
        badges.append("Served from response cache (LLM call skipped)")

    if badges:
        st.info("Controls Active: " + " | ".join(badges))


def _render_debug_sidebar() -> None:
    """Render active LLM status and live application logs in the sidebar for debugging."""
    with st.sidebar:
        st.subheader("Runtime & Debug Logs")
        try:
            provider, model, base_url, _ = _resolve_llm_config()
            st.success(f"LLM: `{provider}` / `{model}`")
            if base_url:
                st.caption(f"Endpoint: `{base_url}`")
        except Exception as exc:
            st.error(f"LLM Config Error: {exc}")

        col_refresh, col_clear = st.columns(2)
        with col_refresh:
            st.button("Refresh Logs", key="sidebar_refresh_logs", use_container_width=True)
        with col_clear:
            if st.button("Clear Logs", key="sidebar_clear_logs", use_container_width=True):
                clear_app_logs()
                st.session_state.pop("last_error", None)
                st.rerun()

        if st.session_state.get("last_error"):
            with st.expander("Last Error Traceback", expanded=True):
                st.code(st.session_state["last_error"], language="python")

        with st.expander("Application Logs (app.log)", expanded=False):
            logs_text = read_app_logs(max_lines=100)
            if logs_text:
                st.code(logs_text, language="log")
            else:
                st.caption("No log entries yet.")


def render_employee_chat_tab() -> None:
    """Render the Employee Chat tab with user selector, profile context, and chat."""
    users = list_users()
    if not users:
        st.warning("No users found in data/mock_db.json.")
        return

    user_ids = list(users.keys())
    selected_user_id = st.selectbox(
        "Logged-in Employee",
        options=user_ids,
        format_func=lambda uid: f"{users[uid]['name']} ({uid})",
    )

    user_ctx = get_user_context(selected_user_id)
    col_dept, col_tickets = st.columns([1, 2])
    with col_dept:
        st.markdown(f"**Department:** {user_ctx['department']}")
    with col_tickets:
        open_tickets = user_ctx["open_tickets"]
        if open_tickets:
            ticket_labels = ", ".join(
                f"`{t['ticket_id']}` ({t['category']} - {t['summary']})"
                for t in open_tickets
            )
            st.markdown(f"**Open Tickets:** {ticket_labels}")
        else:
            st.markdown("**Open Tickets:** None")

    st.divider()

    chat_histories: dict[str, list[dict]] = st.session_state.setdefault("chat_histories", {})
    messages = chat_histories.setdefault(selected_user_id, [])

    for entry in messages:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry["role"] == "assistant" and entry.get("record"):
                _render_message_meta(entry["record"])

    prompt = st.chat_input("Describe your IT issue...")
    if prompt:
        with st.spinner("Analyzing request..."):
            try:
                record = process_message(selected_user_id, prompt)
                record = log_conversation(record)
                st.session_state.pop("last_error", None)
                displayed_user_prompt = record.get("masked_message", prompt)
                messages.append({"role": "user", "content": displayed_user_prompt})
                with st.chat_message("user"):
                    st.markdown(displayed_user_prompt)

                reply = record["response"]
                with st.chat_message("assistant"):
                    st.markdown(reply)
                    _render_message_meta(record)
                messages.append({"role": "assistant", "content": reply, "record": record})
                if record.get("ticket_id"):
                    st.rerun()
            except Exception as exc:
                tb_text = traceback.format_exc()
                logger.exception("UI error while processing request for user_id=%s", selected_user_id)
                st.session_state["last_error"] = tb_text
                st.error(f"Error processing request: {exc}")
                with st.expander("Error Traceback & Debug Details", expanded=True):
                    st.code(tb_text, language="python")


def _select_index(options: list[str], current: str | None) -> int:
    """Return index of current option if present, else 0."""
    if current in options:
        return options.index(current)
    return 0


def _format_changes(changes: dict) -> str:
    """Format before-and-after field changes into a readable summary string."""
    if not changes:
        return "No field values changed"
    return "; ".join(
        f"{field}: {vals.get('old')} -> {vals.get('new')}"
        for field, vals in changes.items()
    )


def render_dashboard_tab() -> None:
    """Render the Helpdesk Lead Dashboard tab with metrics, table, overrides, and audit trail."""
    records = load_conversations()
    config = load_config()

    total = len(records)
    answered = sum(1 for r in records if r.get("outcome") == "Answered")
    tickets_raised = sum(1 for r in records if r.get("outcome") == "Ticket raised")
    refused = sum(1 for r in records if r.get("outcome") == "Refused")
    cache_hits = sum(1 for r in records if r.get("cache_hit"))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total", total)
    c2.metric("Answered", answered)
    c3.metric("Tickets Raised", tickets_raised)
    c4.metric("Refused", refused)
    c5.metric("Cache Hits", cache_hits)

    cache_stats = get_cache_stats()
    col_cache_info, col_cache_btn = st.columns([4, 1])
    with col_cache_info:
        st.caption(
            f"Response Cache: **{cache_stats['entries']}** active entries · "
            f"**{cache_stats['total_hits']}** cumulative cache hits"
        )
    with col_cache_btn:
        if st.button("Clear Cache", key="dashboard_clear_cache", use_container_width=True):
            clear_cache()
            st.success("Response cache cleared.")
            st.rerun()

    st.divider()

    if not records:
        st.info("No conversations logged yet. Send a message in the Employee Chat tab.")
    else:
        rows = [
            {
                "Conv ID": r.get("conv_id", "—"),
                "Timestamp": r.get("timestamp", ""),
                "User": f"{r.get('user_name', r.get('user_id', ''))} ({r.get('user_id', '')})",
                "Message": r.get("masked_message", r.get("message", "")),
                "Category": r.get("category", ""),
                "Priority": r.get("priority", ""),
                "Outcome": r.get("outcome", ""),
                "Confidence": (
                    f"{float(r['confidence']):.2f}" if r.get("confidence") is not None else "—"
                ),
                "KB / Ticket ID": _format_reference(r),
                "Cache Hit": "Yes" if r.get("cache_hit") else "No",
                "Safety Flags": _format_safety_flags(r),
                "Overridden": "Yes" if r.get("overridden") else "No",
                "Reasoning": r.get("reasoning", ""),
            }
            for r in reversed(records)
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

        st.subheader("Human Agent Override")
        overridable = [r for r in records if r.get("conv_id")]
        if not overridable:
            st.info("No conversations with a conv_id are available for override.")
        else:
            conv_map = {r["conv_id"]: r for r in overridable}
            conv_ids = [r["conv_id"] for r in reversed(overridable)]

            selected_conv_id = st.selectbox(
                "Select Conversation ID",
                options=conv_ids,
                format_func=lambda cid: (
                    f"{cid} — {conv_map[cid].get('user_id', '')}: "
                    f"{str(conv_map[cid].get('message', ''))[:60]}"
                ),
            )
            current_rec = conv_map[selected_conv_id]

            categories = config.get("categories", [])
            priorities = config.get("priorities", [])
            outcomes = config.get("outcomes", [])

            with st.form(f"override_form_{selected_conv_id}"):
                col_cat, col_pri, col_out = st.columns(3)
                with col_cat:
                    new_category = st.selectbox(
                        "New Category",
                        options=categories,
                        index=_select_index(categories, current_rec.get("category")),
                    )
                with col_pri:
                    new_priority = st.selectbox(
                        "New Priority",
                        options=priorities,
                        index=_select_index(priorities, current_rec.get("priority")),
                    )
                with col_out:
                    new_outcome = st.selectbox(
                        "New Outcome",
                        options=outcomes,
                        index=_select_index(outcomes, current_rec.get("outcome")),
                    )

                col_agent, col_reason = st.columns([1, 2])
                with col_agent:
                    agent_name = st.text_input("Agent Name", value="helpdesk.lead")
                with col_reason:
                    reason = st.text_input(
                        "Override Reason (required)",
                        placeholder="Explain why the AI decision is being overridden...",
                    )

                submitted = st.form_submit_button("Save Override")
                if submitted:
                    if not reason.strip():
                        st.error("Override reason is required before saving.")
                    else:
                        try:
                            override_decision(
                                conv_id=selected_conv_id,
                                new_category=new_category,
                                new_priority=new_priority,
                                new_outcome=new_outcome,
                                reason=reason,
                                agent_name=agent_name,
                            )
                            logger.info(
                                "Human override saved conv_id=%s by=%s",
                                selected_conv_id,
                                agent_name.strip() or "helpdesk.lead",
                            )
                            st.success(f"Override saved for {selected_conv_id}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to save override: {exc}")

        audit_entries: list[dict[str, str]] = []
        for rec in records:
            cid = rec.get("conv_id", "—")
            for entry in rec.get("audit_trail", []):
                audit_entries.append(
                    {
                        "Timestamp": entry.get("timestamp", ""),
                        "Conv ID": cid,
                        "Agent": entry.get("agent_name", ""),
                        "Changes": _format_changes(entry.get("changes", {})),
                        "Reason": entry.get("reason", ""),
                    }
                )
        audit_entries.sort(key=lambda item: item["Timestamp"])

        with st.expander(f"Audit Trail ({len(audit_entries)})", expanded=bool(audit_entries)):
            if not audit_entries:
                st.caption("No human overrides recorded yet.")
            else:
                st.dataframe(pd.DataFrame(audit_entries), width="stretch", hide_index=True)

    with st.expander("System & Error Logs (app.log)", expanded=False):
        logs_text = read_app_logs(max_lines=200)
        if logs_text:
            st.code(logs_text, language="log")
        else:
            st.caption("No log entries recorded yet.")


tab_chat, tab_dashboard = st.tabs(["Employee Chat", "Helpdesk Lead Dashboard"])

with tab_chat:
    render_employee_chat_tab()

with tab_dashboard:
    render_dashboard_tab()

_render_debug_sidebar()
