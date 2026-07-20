# Setup and deployment

- [Local development](#local-development)
- [Configuration reference](#configuration-reference)
- [Running the system](#running-the-system)
- [Choosing an administrator channel](#choosing-an-administrator-channel)
- [Choosing a ledger backend](#choosing-a-ledger-backend)
- [Production considerations](#production-considerations)
- [Operating the system](#operating-the-system)
- [Troubleshooting](#troubleshooting)

---

## Local development

> **Python 3.11–3.14.** Verified on 3.14. On Windows, bare `python` resolves to the Microsoft
> Store stub — use `py`.

```bash
py -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements-dev.txt
pip install -e .                  # puts parking_bot on the path for `python -m`

copy .env.example .env            # then set ANTHROPIC_API_KEY
docker compose up -d              # Milvus on localhost:19530
python scripts/bootstrap.py       # create + seed SQLite, build the vector index
```

**No Docker?** Set `VECTOR_STORE=memory` and re-run `bootstrap.py`. The in-process backend
implements the same interface; the index is rebuilt per process.

**Verify without an API key:**

```bash
python scripts/demo_escalation.py    # the whole chain, ~2s, no network
pytest                               # 606 tests
```

The first run downloads the embedding model (~90 MB) from Hugging Face. Everything after is
offline.

---

## Configuration reference

Everything is environment-driven; see `.env.example` for the annotated version.

### Core

| Variable | Default | Notes |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | — | Required for live model calls. The system degrades without it. |
| `LLM_MODEL` | `claude-opus-4-8` | |
| `LLM_THINKING` | `disabled` | `adaptive` trades latency for depth. |
| `LLM_EFFORT` | `high` | Only applies when thinking is adaptive. |
| `VECTOR_STORE` | `milvus` | or `memory` |
| `MILVUS_URI` | `http://localhost:19530` | |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Runs locally. |
| `SQLITE_PATH` | `./data/parking.db` | |

### Administrator escalation

| Variable | Default | Notes |
| --- | --- | --- |
| `ADMIN_CHANNEL` | `inbox` | `inbox`, `email`, `rest` |
| `APPROVAL_TTL_HOURS` | `24` | After this an unanswered request expires. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USE_TLS`, `SMTP_FROM`, `ADMIN_EMAIL` | — | Email channel, outbound. |
| `IMAP_HOST`, `IMAP_PORT`, `IMAP_USERNAME`, `IMAP_PASSWORD` | — | Email channel, inbound. Leave `IMAP_HOST` empty to send without polling. |
| `ADMIN_WEBHOOK_URL`, `ADMIN_WEBHOOK_TOKEN` | — | REST channel, outbound. |
| `ADMIN_CALLBACK_TOKEN` | — | **Empty disables `POST /admin/callback` entirely.** |

### Ledger

| Variable | Default | Notes |
| --- | --- | --- |
| `LEDGER_BACKEND` | `stdio` | `stdio`, `http`, `direct`, `off` |
| `LEDGER_PATH` | `./data/ledger/confirmed-reservations.txt` | |
| `LEDGER_ROOT` | `./data/ledger` | Every path must resolve inside this. |
| `LEDGER_MAX_BYTES` | `5242880` | Rotates past this. |
| `MCP_HOST`, `MCP_PORT`, `MCP_URL` | `127.0.0.1:8765` | HTTP transport only. |
| `MCP_AUTH_TOKEN` | — | **The HTTP transport refuses to start without it.** |
| `MCP_RATE_LIMIT_PER_MINUTE` | `120` | |

---

## Running the system

Three processes for the full experience:

```bash
uvicorn api.main:app --reload                 # API + docs at :8000/docs
streamlit run ui/app.py                       # customer chat, :8501
streamlit run ui/admin.py --server.port 8502  # approval queue, :8502
```

The MCP ledger server needs no separate start-up under the default `stdio` backend — the API
spawns it as a child process on first use.

### Two entry points

| Route | Drives | Use for |
| --- | --- | --- |
| `POST /chat` | The customer agent alone | A chat widget wanting a reply per turn |
| `POST /pipeline/chat` | The whole orchestrated workflow | An operations view of where a booking is |

Both are supported. The pipeline pauses mid-turn when a reservation needs approval:

```bash
curl -X POST localhost:8000/pipeline/chat \
  -H 'content-type: application/json' \
  -d '{"message": "book me a space tomorrow 9-5", "thread_id": "demo"}'
# → {"stage": "awaiting_approval", "interrupt_payload": {...}}

curl -X POST localhost:8000/pipeline/demo/decision \
  -H 'content-type: application/json' \
  -d '{"decision": "approved", "note": "bay 3B", "decided_by": "Dana"}'
# → {"stage": "complete", "state": {"ledger_written": true, ...}}
```

---

## Choosing an administrator channel

### `inbox` (default)

Nothing to configure. The manager works from the Streamlit panel. Use for demos, single-site
operations, and as the always-available fallback.

### `email`

```bash
python -m aiosmtpd -n -l localhost:1025    # local debug server; pip install aiosmtpd
```

```ini
ADMIN_CHANNEL=email
SMTP_HOST=localhost
SMTP_PORT=1025
IMAP_HOST=imap.example.com     # set to collect replies
```

Replies are matched by the `[AR-XXXXXX]` token in the subject or body, and the quoted original
is stripped before the agent reads it — otherwise every reply would contain the approve/reject
tokens we sent ourselves.

**Inbound needs a schedule.** `POST /admin/poll` drains the mailbox; put it on a cron or systemd
timer, or use the button in the panel.

### `rest`

```ini
ADMIN_CHANNEL=rest
ADMIN_WEBHOOK_URL=https://ops.example/parking
ADMIN_WEBHOOK_TOKEN=<sent as Bearer on outbound>
ADMIN_CALLBACK_TOKEN=<required on inbound>
```

```bash
curl -X POST https://parking.example/admin/callback \
  -H "x-admin-token: $ADMIN_CALLBACK_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"request_id": "AR-4H7KQ2", "decision": "approved", "decided_by": "ops bridge"}'
```

The callback is **disabled** unless `ADMIN_CALLBACK_TOKEN` is set. Tokens are compared in
constant time.

---

## Choosing a ledger backend

| Backend | Use when |
| --- | --- |
| `stdio` (default) | Single node. No open port, no token, nothing to leak. |
| `http` | Several services share one ledger, or it runs on separate infrastructure. |
| `direct` | The fallback the brief allows for; no subprocess. |
| `off` | The file is not wanted. |

### Running the HTTP transport

```bash
export MCP_AUTH_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python -m mcp_server.server --transport http --host 0.0.0.0 --port 8765
```

Then on the API side: `LEDGER_BACKEND=http`, `MCP_URL=http://ledger-host:8765/mcp`, and the
same `MCP_AUTH_TOKEN`.

### In another MCP client

```json
{
  "mcpServers": {
    "parking-ledger": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "env": { "LEDGER_PATH": "/srv/parking/ledger.txt" }
    }
  }
}
```

---

## Production considerations

This is coursework, and the gaps should be stated rather than discovered.

**Needed before real traffic:**

| Gap | What to do |
| --- | --- |
| The admin panel has no authentication | Put SSO in front of it. It is localhost-bound and assumes a trusted operator. |
| Conversation and pipeline state use `MemorySaver` | Swap for `SqliteSaver` or `PostgresSaver` so threads survive a restart. Escalations and decisions are already durable — they live in SQL. |
| SQLite | Fine for one node. Move to Postgres for more, and the repository layer is the only thing that changes. |
| The rate limiter is per process | Move to a shared counter if running more than one instance. |
| Rotated ledgers accumulate | Add a retention policy. |
| No outbound push to the customer | The customer learns of a decision when they next ask; pushing needs a contact detail the reservation flow does not collect. |

**Already handled:** durable escalation across restarts, idempotent ledger writes, path
confinement, injection-proof entry formatting, constant-time token comparison, graceful
degradation of every external dependency.

### Scaling notes

The three components scale differently, which the load report reflects:

- **Retrieval** is CPU-bound on the local embedding model. Scales with cores; ~135 turns/s
  measured at 4 workers.
- **Approval** is SQLite-write-bound. This is the first thing to hit a wall at scale, and the
  reason to move to Postgres.
- **The ledger** is lock-bound by design — writes are serialised so lines cannot interleave.
  ~86 writes/s measured. If that ever becomes the constraint, shard by site rather than
  loosening the lock.

---

## Operating the system

### Health

```bash
curl localhost:8000/health              # model, vector store, admin channel
curl localhost:8000/admin/ledger/health # MCP server reachability and entry count
```

### Routine checks

```bash
curl localhost:8000/admin/requests        # what is waiting for a decision
curl localhost:8000/admin/ledger/pending  # approved but not yet written
curl -X POST localhost:8000/admin/ledger/retry
```

Both retry endpoints are idempotent and safe on a timer.

### Reports

```bash
python -m parking_bot.evaluation.run_eval --strict     # retrieval + guard rails
python -m parking_bot.evaluation.load_test             # per-component performance
```

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `VectorStoreError: could not connect to Milvus` | Milvus is not running. `docker compose up -d`, or set `VECTOR_STORE=memory`. |
| `MissingApiKeyError` | `ANTHROPIC_API_KEY` unset. The system still escalates and records — only briefings and reply-parsing degrade. |
| Approvals never arrive by email | Check `/admin/requests`: if `delivered` is false, the error is on the request. The panel still works. |
| Ledger entries missing | `GET /admin/ledger/pending`, then `POST /admin/ledger/retry`. |
| MCP server writes to the wrong file | The SDK gives children a scrubbed environment; `LEDGER_PATH` must be passed explicitly. The client does this — check `GET /admin/ledger/health` for the path it actually used. |
| `PipelineError: not waiting for a decision` | The thread already completed, or never paused. `GET /pipeline/{thread_id}`. |
| Tests fail on a fresh clone | `pip install -e .`, and check Python is 3.11+. |
