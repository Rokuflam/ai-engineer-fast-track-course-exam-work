# Parking Assistant — RAG chatbot with human-in-the-loop reservations

An intelligent chatbot that answers questions about parking (general info, opening hours,
prices, availability, location), collects reservation details interactively, and routes every
booking to a human administrator for approval before it is confirmed.

> **Status: scaffolding.** The project skeleton, configuration, and tooling are in place.
> Stage implementations land one at a time — see [Stages](#stages).

## Stack

| Concern | Choice | Why |
| --- | --- | --- |
| Language | Python 3.11+ | |
| LLM | Anthropic Claude (`claude-opus-4-8`) via `langchain-anthropic` | |
| Orchestration | LangChain + LangGraph | LangGraph's `interrupt` gives us human-in-the-loop for free |
| Vector DB | Milvus (standalone, Docker) | One of the recommended options; pluggable backend |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, run locally | Anthropic has no embeddings endpoint; local means no second API key |
| API | FastAPI | Holds the graph, exposes chat + admin endpoints |
| UI | Streamlit (user chat + admin approval panel) | |

### Vector store

`milvus-lite`, the embedded single-file build, **does not support Windows**. So Milvus runs as a
standalone service via `docker-compose.yml`. A second backend, `VECTOR_STORE=memory`, keeps the
same interface in-process — that is what the test suite and CI use, so neither needs Docker.

## Setup

> **Python version.** Use 3.11 or 3.12. The only interpreter currently on this machine is 3.14,
> and `torch` (a `sentence-transformers` dependency) has no 3.14 wheels yet — `pip install` will
> fail. Install 3.12 and create the venv with `py -3.12 -m venv .venv`.
>
> Note also that bare `python` on this machine resolves to the Microsoft Store stub; use `py`.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements-dev.txt

copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
# then set ANTHROPIC_API_KEY in .env

docker compose up -d            # starts Milvus on localhost:19530
```

## Usage

_Populated as each stage lands._

## Project structure

```
src/parking_bot/
  config.py                 environment-backed settings (pydantic-settings)
  data/                     knowledge base + parking lot fixtures
  stage1_rag/               ingestion, retrieval, grounded Q&A
  stage2_reservation/       reservation model, storage, collection tools
  stage3_hitl/              LangGraph state machine + admin approval gate
  stage4_security_eval/     sensitive-data guardrails + performance evaluation
api/                        FastAPI application
ui/                         Streamlit user chat and admin panel
tests/                      pytest suite (2+ tests per module)
```

## Stages

| Stage | Scope | Status |
| --- | --- | --- |
| 1 | RAG over the parking knowledge base — info, hours, prices, availability, location | not started |
| 2 | Interactive reservation intake — name, surname, car number, period | not started |
| 3 | Human-in-the-loop: administrator confirms or rejects each reservation | not started |
| 4 | Sensitive-data protection + performance evaluation (latency, retrieval accuracy) | not started |

## Testing

```bash
pytest                       # unit tests, in-memory vector store, no API key needed
pytest -m integration        # requires Milvus running and ANTHROPIC_API_KEY set
```

## CI

`.github/workflows/ci.yml` runs `ruff` and the non-integration test suite on every push and
pull request, against `VECTOR_STORE=memory`.
