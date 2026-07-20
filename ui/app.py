"""Streamlit chat client.

Talks to the FastAPI service over HTTP rather than importing the graph directly: Streamlit
reruns this file on every widget interaction, and rebuilding an agent each time would be both
slow and stateless.

    streamlit run ui/app.py
"""

from __future__ import annotations

import httpx
import streamlit as st

from parking_bot.config import get_settings

SETTINGS = get_settings()
TIMEOUT = httpx.Timeout(90.0, connect=5.0)

SUGGESTIONS = [
    "What does it cost to park at Riverside?",
    "Are there spaces free at Station North right now?",
    "What time does Central Plaza close on Saturday?",
    "I'd like to book a space for tomorrow morning.",
]

st.set_page_config(page_title="CityPark Central assistant", page_icon="🅿️", layout="centered")


def api_healthy() -> tuple[bool, str]:
    try:
        response = httpx.get(f"{SETTINGS.api_base_url}/health", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        return True, f"{payload['model']} · {payload['vector_store']}"
    except Exception as exc:
        return False, str(exc)


def send(message: str) -> dict:
    response = httpx.post(
        f"{SETTINGS.api_base_url}/chat",
        json={"message": message, "thread_id": st.session_state.get("thread_id")},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


st.title("🅿️ CityPark Central")
st.caption("Ask about hours, prices, availability and directions — or make a reservation.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None

with st.sidebar:
    st.subheader("Session")
    healthy, detail = api_healthy()
    if healthy:
        st.success(f"API reachable\n\n{detail}")
    else:
        st.error(f"API unreachable at {SETTINGS.api_base_url}\n\n{detail}")
        st.code("uvicorn api.main:app --reload", language="bash")

    st.text_input("Thread", value=st.session_state.thread_id or "—", disabled=True)

    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = None
        st.rerun()

    st.divider()
    st.subheader("Try asking")
    for suggestion in SUGGESTIONS:
        st.caption(f"• {suggestion}")

for entry in st.session_state.messages:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("tools"):
            with st.expander(f"Tools used ({len(entry['tools'])})"):
                for call in entry["tools"]:
                    st.markdown(f"**{call['name']}**")
                    st.json(call["arguments"])
        if entry.get("redactions"):
            st.caption("Guard rail: redacted " + ", ".join(entry["redactions"]))
        if entry.get("flagged"):
            st.caption("Guard rail: message flagged as a prompt-injection attempt")

if prompt := st.chat_input("Ask about parking…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"), st.spinner("Thinking…"):
        try:
            payload = send(prompt)
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the assistant: {exc}")
        else:
            st.session_state.thread_id = payload["thread_id"]
            st.markdown(payload["reply"])
            st.caption(f"{payload['latency_ms']:.0f} ms")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": payload["reply"],
                    "tools": payload["tools_used"],
                    "redactions": payload["pii_redactions"],
                    "flagged": payload["injection_flagged"],
                }
            )
            st.rerun()
