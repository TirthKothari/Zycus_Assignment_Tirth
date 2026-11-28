"""Streamlit UI and dashboard for the IT Helpdesk AI Assistant."""

from __future__ import annotations

import traceback

import pandas as pd
import streamlit as st

from agent import _resolve_llm_config, process_message
from storage import (
    clear_app_logs,
    configure_logging,
    load_conversations,
    log_conversation,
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


def _render_message_meta(record: dict) -> None:
    """Display outcome, category, priority, and KB/Ticket metadata under an assistant reply."""
    meta_parts = [
        f"**Outcome:** {record.get('outcome', '—')}",
        f"**Category:** {record.get('category', '—')}",
        f"**Priority:** {record.get('priority', '—')}",
    ]
    if record.get("cited_kb_id"):
        meta_parts.append(f"**KB:** `{record['cited_kb_id']}`")
    if record.get("ticket_id"):
        meta_parts.append(f"**Ticket:** `{record['ticket_id']}`")
    st.caption(" · ".join(meta_parts))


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
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing request..."):
                try:
                    record = process_message(selected_user_id, prompt)
                    log_conversation(record)
                    st.session_state.pop("last_error", None)
                    reply = record["response"]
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


def render_dashboard_tab() -> None:
    """Render the Helpdesk Lead Dashboard tab with summary metrics and conversation log."""
    records = load_conversations()

    total = len(records)
    answered = sum(1 for r in records if r.get("outcome") == "Answered")
    tickets_raised = sum(1 for r in records if r.get("outcome") == "Ticket raised")
    refused = sum(1 for r in records if r.get("outcome") == "Refused")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", total)
    c2.metric("Answered", answered)
    c3.metric("Tickets Raised", tickets_raised)
    c4.metric("Refused", refused)

    st.divider()

    if not records:
        st.info("No conversations logged yet. Send a message in the Employee Chat tab.")
    else:
        rows = [
            {
                "Timestamp": r.get("timestamp", ""),
                "User": f"{r.get('user_name', r.get('user_id', ''))} ({r.get('user_id', '')})",
                "Message": r.get("message", ""),
                "Category": r.get("category", ""),
                "Priority": r.get("priority", ""),
                "Outcome": r.get("outcome", ""),
                "KB / Ticket ID": _format_reference(r),
                "Reasoning": r.get("reasoning", ""),
            }
            for r in reversed(records)
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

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
