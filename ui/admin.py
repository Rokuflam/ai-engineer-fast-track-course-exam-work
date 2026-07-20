"""Streamlit admin panel: the duty manager's queue.

This is the channel that always works. Email and REST are additions on top; if either is
misconfigured the requests still land here, which is why the panel shows delivery failures
rather than hiding them.

    streamlit run ui/admin.py
"""

from __future__ import annotations

import httpx
import streamlit as st

from parking_bot.config import get_settings

SETTINGS = get_settings()
TIMEOUT = httpx.Timeout(90.0, connect=5.0)

BADGE = {"approve": "🟢", "review": "🟡", "reject": "🔴"}

st.set_page_config(page_title="Approvals — CityPark Central", page_icon="🛂", layout="wide")


def api(method: str, path: str, **kwargs) -> httpx.Response:
    response = httpx.request(
        method, f"{SETTINGS.api_base_url}{path}", timeout=TIMEOUT, **kwargs
    )
    response.raise_for_status()
    return response


def decide(request_id: str, decision: str, note: str) -> None:
    try:
        payload = api(
            "POST",
            f"/admin/requests/{request_id}/decision",
            json={"decision": decision, "note": note, "decided_by": SETTINGS.admin_name},
        ).json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json().get("detail", str(exc))
        st.error(f"Could not record the decision: {detail}")
        return
    except httpx.HTTPError as exc:
        st.error(f"Could not reach the API: {exc}")
        return

    st.success(
        f"{request_id} {payload['decision']} — reservation is now "
        f"{payload['reservation_status']}."
    )
    st.rerun()


st.title("🛂 Reservation approvals")

with st.sidebar:
    st.subheader("Service")
    try:
        health = api("GET", "/health").json()
        st.success(f"API reachable\n\nchannel: {health['admin_channel']}")
    except httpx.HTTPError as exc:
        st.error(f"API unreachable at {SETTINGS.api_base_url}\n\n{exc}")
        st.code("uvicorn api.main:app --reload", language="bash")
        st.stop()

    st.caption(f"Signed in as **{SETTINGS.admin_name}**")

    st.divider()
    st.subheader("Ledger")
    try:
        ledger = api("GET", "/admin/ledger/health").json()
        if ledger.get("ok"):
            st.success(f"{ledger['backend']} · {ledger.get('entries', 0)} entries")
        else:
            st.error(f"{ledger.get('backend')} unreachable\n\n{ledger.get('detail', '')}")

        outstanding = api("GET", "/admin/ledger/pending").json()
        if outstanding:
            # Surfaced rather than hidden: an approved reservation missing from the ledger is
            # exactly the state someone needs to know about.
            st.warning(f"{len(outstanding)} approved but not yet written")
            if st.button("Retry ledger writes", use_container_width=True):
                result = api("POST", "/admin/ledger/retry").json()
                st.success(f"Recorded {result['recorded']} of {result['attempted']}.")
                st.rerun()
    except httpx.HTTPError as exc:
        st.warning(f"Ledger status unavailable: {exc}")

    st.divider()
    if st.button("Refresh queue", use_container_width=True):
        st.rerun()

    if health["admin_channel"] == "email" and st.button(
        "Check for email replies", use_container_width=True
    ):
        results = api("POST", "/admin/poll").json()
        st.info(f"Processed {len(results)} repl{'y' if len(results) == 1 else 'ies'}.")

    st.divider()
    st.subheader("Ask the assistant")
    st.caption("Questions about the queue, answered from the database.")
    question = st.text_input("e.g. why was AR-… flagged?", key="assistant_q")
    if question:
        try:
            answer = api(
                "POST",
                "/admin/assistant",
                json={"message": question, "thread_id": st.session_state.get("admin_thread")},
            ).json()
            st.session_state.admin_thread = answer["thread_id"]
            st.markdown(answer["reply"])
            if answer["tools_used"]:
                st.caption("Tools: " + ", ".join(answer["tools_used"]))
        except httpx.HTTPError as exc:
            st.warning(f"Assistant unavailable: {exc}")

try:
    queue = api("GET", "/admin/requests").json()
except httpx.HTTPError as exc:
    st.error(f"Could not load the queue: {exc}")
    st.stop()

if not queue:
    st.info("Nothing is waiting for a decision.")
    st.stop()

st.caption(f"{len(queue)} waiting")

for item in queue:
    badge = BADGE.get(item["recommendation"], "⚪")
    header = (
        f"{badge}  {item['request_id']} · {item['customer']} · {item['plate']} · {item['site']}"
    )

    with st.expander(header, expanded=item["recommendation"] != "approve"):
        left, right = st.columns([3, 2])

        with left:
            try:
                detail = api("GET", f"/admin/requests/{item['request_id']}").json()
            except httpx.HTTPError as exc:
                st.warning(f"Could not load the briefing: {exc}")
                detail = None

            if detail:
                st.markdown(detail["briefing"])
                if detail["history"]:
                    with st.popover("Audit trail"):
                        for event in detail["history"]:
                            st.text(
                                f"{event['at'][:19].replace('T', ' ')} "
                                f"[{event['actor']}] {event['kind']}"
                                + (f" — {event['detail']}" if event["detail"] else "")
                            )

        with right:
            st.markdown(f"**Reservation** {item['reservation_reference']}")
            st.markdown(
                f"{item['starts_at'][:16].replace('T', ' ')} → "
                f"{item['ends_at'][:16].replace('T', ' ')}"
            )
            st.markdown(f"**Recommendation** {item['recommendation']}")

            if item["risk_notes"]:
                st.markdown("**Findings**")
                for note in item["risk_notes"]:
                    st.markdown(f"- {note}")

            if not item["delivered"]:
                st.warning(
                    f"Not delivered over {item['channel']}: "
                    f"{item['delivery_error'] or 'unknown reason'}"
                )

            note = st.text_input(
                "Note for the customer (optional)", key=f"note_{item['request_id']}"
            )
            approve, reject = st.columns(2)
            with approve:
                if st.button("Approve", key=f"a_{item['request_id']}", type="primary",
                             use_container_width=True):
                    decide(item["request_id"], "approved", note)
            with reject:
                if st.button("Reject", key=f"r_{item['request_id']}",
                             use_container_width=True):
                    decide(item["request_id"], "rejected", note)
