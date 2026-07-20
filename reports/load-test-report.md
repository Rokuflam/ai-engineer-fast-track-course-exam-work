# Load test report

Generated 2026-07-20 19:17 UTC on Python 3.14.

200 operations per suite, 4 concurrent workers. The language model is stubbed: these figures measure retrieval, guard rails, SQL, the escalation hand-off, the MCP write path and the graph machinery, not Anthropic's network.

| Suite | Ops | Workers | Throughput | p50 | p95 | Max | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chatbot turn (retrieval) | 200 | 4 | 37.5/s | 89.37 ms | 258.56 ms | 315.12 ms | 0 |
| approval (escalate+decide) | 200 | 4 | 13.7/s | 202.66 ms | 576.75 ms | 3858.37 ms | 0 |
| ledger write (direct) | 200 | 4 | 53.6/s | 72.41 ms | 82.25 ms | 151.48 ms | 0 |
| full pipeline (3 stages) | 200 | 4 | 10.5/s | 300.49 ms | 966.88 ms | 2115.55 ms | 0 |

## Notes

- **chatbot turn (retrieval)** — model stubbed; measures retrieval + guard rails
- **approval (escalate+decide)** — includes the ledger write on approval
- **ledger write (direct)** — 200 lines written, 0 malformed
- **full pipeline (3 stages)** — converse -> escalate -> interrupt -> resume -> record
