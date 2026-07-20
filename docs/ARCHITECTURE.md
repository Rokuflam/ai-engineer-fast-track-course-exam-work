# Architecture

How the CityPark Central assistant is put together, and why each piece is the shape it is.

- [The shape of the system](#the-shape-of-the-system)
- [The orchestrated pipeline](#the-orchestrated-pipeline)
- [Agent 1 — the customer agent](#agent-1--the-customer-agent)
- [Agent 2 — the administrator agent](#agent-2--the-administrator-agent)
- [The MCP ledger server](#the-mcp-ledger-server)
- [Data model](#data-model)
- [Cross-cutting concerns](#cross-cutting-concerns)
- [Decisions and their reasons](#decisions-and-their-reasons)

---

## The shape of the system

Four subsystems, one workflow.

```
      customer                                                     duty manager
         │                                                              │
         ▼                                                              ▼
   Streamlit chat ──────HTTP──────► FastAPI ◄──────HTTP────── Streamlit admin panel
                                       │                              ▲
                                       │                              │
                          ┌────────────┴────────────┐        email / REST webhook
                          ▼                         ▼                 │
                 ORCHESTRATION (LangGraph) ────────────────────────────┘
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
  CUSTOMER AGENT    ADMIN AGENT        MCP LEDGER SERVER
  (LangGraph)       (LCEL + agent)     (FastMCP, stdio/HTTP)
        │                 │                  │
        ▼                 ▼                  ▼
   Milvus + SQLite    SQLite            ledger .txt
```

Every subsystem is usable on its own. The customer agent answers questions without the
pipeline; the admin panel resolves approvals whether or not a pipeline thread is waiting; the
MCP server is a standard MCP server that works in any client. The orchestration composes them
rather than owning them, which is what makes each one independently testable.

---

## The orchestrated pipeline

`src/parking_bot/orchestration/` — a LangGraph `StateGraph` spanning all three stages.

```mermaid
graph TD;
	__start__([__start__]):::first
	converse(converse)
	escalate(escalate)
	await_decision(await_decision)
	record(record)
	__end__([__end__]):::last
	__start__ --> converse;
	converse -.-> __end__;
	converse -.-> escalate;
	escalate -.-> __end__;
	escalate -.-> await_decision;
	await_decision -.-> __end__;
	await_decision -.-> record;
	record --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

`GET /pipeline/graph` returns this diagram from the compiled graph, so the documentation cannot
drift from the running topology.

| Node | Stage | What it does |
| --- | --- | --- |
| `converse` | 1 | Runs the customer agent. Records a reservation if the turn produced one. |
| `escalate` | 2a | Raises the approval request and sends it over the configured channel. |
| `await_decision` | 2b | `interrupt()` — the graph suspends and is checkpointed. |
| `record` | 3 | Applies the decision, writes the ledger via MCP, notifies the customer. |

### Why the pause is a real suspension

`await_decision` calls LangGraph's `interrupt()`, which checkpoints the workflow and returns.
Nothing is held in memory while a human thinks. That has consequences worth stating plainly:

- An approval that takes three hours costs nothing while it waits — no thread, no connection.
- The pause survives a process restart, given a durable checkpointer.
- Any channel can resolve it. The admin panel, an email reply and the REST callback all resume
  the same thread.

A function blocking on a queue would satisfy the diagram but none of those properties.

### State

One `PipelineState` spans all three stages, because they are one workflow rather than three
systems that share a database. It is deliberately flat and JSON-serialisable: LangGraph
persists it between the interrupt and the resume, so anything holding a live object — a
connection, a model client — could not survive the round trip.

### Routing

Conditional edges, not a linear chain: most turns are questions and end after `converse`. Only
a turn that actually produced a reservation continues to `escalate`. A resume the graph cannot
interpret returns to the interrupt rather than recording something nobody agreed to.

---

## Agent 1 — the customer agent

`src/parking_bot/agent/` — a hand-built `StateGraph`.

```
input_guard ──(injection suspected)──> output_guard ──> END
     │
     └──> assistant ──(tool calls)──> tools ──┐
               │                              │
               └──(no tool calls)──> output_guard ──> END
```

Hand-built rather than `create_agent` because it needs custom nodes: guard rails must stand on
*every* path out of the assistant, including the injection short-circuit and anything added
later. A decorator around the call site is easy to forget; a node in the graph is not.

**Tools**, split by the nature of the data behind them:

| Tool | Source | Why |
| --- | --- | --- |
| `search_parking_information` | Milvus | Descriptive prose tolerates paraphrase; semantic matching is the point. |
| `get_site_prices`, `get_site_availability`, `get_site_opening_hours`, `list_parking_sites` | SQLite | Must be exact and current. Vector search returns what is *similar*, not what is *true today*. |
| `submit_reservation`, `check_reservation` | SQLite + escalation | Writes, and the hand-off to agent 2. |

---

## Agent 2 — the administrator agent

`src/parking_bot/admin_agent/` — three jobs, each built with the tool that fits it.

| Job | Built with | Why |
| --- | --- | --- |
| Check capacity, opening hours, policy | Plain Python over SQL (`risk.py`) | Arithmetic. A manager told "the site is full" needs that to be true. |
| Draft the briefing | LCEL chain: `prompt \| model \| StrOutputParser` | Turning findings into something actionable in ten seconds is a writing task. |
| Read the reply | `model.with_structured_output(AdminDecision)` | Deciding whether *"yeah go on then, but stick them on level 3"* is an approval. |
| Answer the manager's questions | `langchain.agents.create_agent` | A standard tool loop over one trusted operator. |

Explicit `APPROVE`/`REJECT` tokens are matched by regex **before** the model is consulted:
that answer is unambiguous, so spending a round trip and accepting any misread probability on
it would be a poor trade. A low-confidence reading is downgraded to *unclear* and the manager
is asked again — confirming a booking they refused costs a bay and their trust.

Both model paths degrade to deterministic fallbacks. No API key means plainer briefings and a
timid keyword parser, not a system that cannot escalate.

### Channels

One interface, three implementations, selected by `ADMIN_CHANNEL`:

| Channel | Outbound | Inbound |
| --- | --- | --- |
| `inbox` (default) | Admin panel queue | Approve/Reject buttons |
| `email` | SMTP | IMAP poll, matched on `[AR-XXXXXX]` in subject or body |
| `rest` | Webhook POST | Authenticated `POST /admin/callback` |

**The admin panel always works**, whichever is configured. A misconfigured mail server degrades
the system to "the manager opens the panel" rather than breaking approvals.

---

## The MCP ledger server

`mcp_server/` — built on the official Python SDK's `FastMCP`.

| Tool | Purpose |
| --- | --- |
| `record_confirmed_reservation` | Append an approved reservation. Idempotent on the reference. |
| `read_ledger` | Read recent entries |
| `is_recorded` | Check whether a reference is already written |
| `ledger_stats` | Entry count, size, last write, rotated files |

Entry format, fixed by the specification:

```
Name | Car Number | Reservation Period | Approval Time
Ada Lovelace | AB12 CDE | 2026-07-27 21:39 to 2026-07-28 05:39 | 2026-07-20 18:39:15 UTC
```

**Why MCP rather than a function that writes a file.** The caller sends a validated
reservation, not a path and some bytes. Path traversal is not something a caller can express,
because the tool signature has no path in it. `LEDGER_BACKEND=direct` is the in-process
fallback the brief allows for; it calls the same store with the same guarantees, minus the
process boundary.

Transports: `stdio` by default (no open port, nothing to authenticate), `http` for a shared
deployment (bearer token, rate limited, refuses to start without a token).

---

## Data model

Two stores, split by the nature of the data.

**Milvus** holds the static corpus: general information, location and access, the booking
process, site rules, payment methods. Chunked on markdown structure, with `sensitivity`
metadata that the retrieval filter enforces.

**SQLite** holds everything that changes or must be exact:

```
parking_lots ──┬── availability          live space counts
               ├── opening_hours         per day of week
               ├── tariffs               hourly / daily cap / evening / weekly
               └── reservations ──┬── approval_requests ── escalation_events
                                  └── customer_notifications
```

`approval_requests` carries `ledger_written_at` and `ledger_error`, so an outstanding write is
a queryable fact rather than something inferred by parsing the ledger back.

`escalation_events` is append-only and is the record of the conversation between the two agents
and the human — *"what happened to AR-4H7KQ2"* has exactly one answer.

---

## Cross-cutting concerns

### Guard rails

Three independent checkpoints, arranged so no single failure leaks:

1. **Input guard** — flags prompt-injection patterns; a flagged message short-circuits to a
   refusal without the model being called.
2. **Retrieval filter** — the primary control. The corpus deliberately contains confidential
   documents; clearance is enforced on results. Unlabelled documents fail closed.
3. **Output guard** — scrubs the finished answer. Confidential content is replaced wholesale;
   personal data becomes labelled placeholders.

### Concurrency

Lazily built singletons use `parking_bot.lazy.Lazy` (double-checked locking). This is not
theoretical tidiness: the load test found four threads each building their own pipeline with
its own checkpointer, so a thread that paused for approval on one graph asked a different graph
whether it was paused and was told no.

The ledger uses an OS-level file lock (`fcntl` on POSIX, `msvcrt` on Windows) plus a
process-local lock, because writers may be separate processes.

### Failure handling

Every layer degrades rather than fails:

| Failure | Consequence |
| --- | --- |
| No API key | Plainer briefings, timid reply parsing. Escalation still works. |
| Mail server down | Request stays open in the admin panel. Booking not lost. |
| MCP server down | Approval stands; the write is queued and retried. |
| Ledger rejects an entry | Recorded against the request; visible in the panel. |

---

## Decisions and their reasons

| Decision | Reason |
| --- | --- |
| Local embeddings (`all-MiniLM-L6-v2`) | Anthropic has no embeddings endpoint. Local keeps the project to one API key and lets tests run offline. |
| Milvus in Docker, not `milvus-lite` | `milvus-lite` has no Windows build. |
| Two vector-store backends | Milvus for deployment; an in-process store so tests and CI need no Docker. |
| Agent 1 hand-built, agent 2 prebuilt | Different shapes. Agent 1 needs custom guard-rail nodes; agent 2 is a standard tool loop. |
| Agents meet in SQL, not in memory | Survives restarts, retryable after an outage, one audit trail. |
| Risk checks in code, not the model | They are comparisons. A wrong answer would be worse than a slow one. |
| Ledger dedupe in a sidecar index | The entry format is fixed at four fields; a fifth would break the contract. |
| Interrupt-based approval | The pause must survive a restart and be resolvable from any channel. |
| Thinking off by default | The tasks are not reasoning-heavy and this is a latency-measured surface. |
