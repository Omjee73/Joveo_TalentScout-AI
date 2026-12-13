# Requirement Traceability

This table maps the requested product behaviors to implementation, tests, and
remaining verification. Local test evidence is not a substitute for provider
or deployment evidence.

| Requirement | Implementation | Automated evidence | Status / remaining work |
| --- | --- | --- | --- |
| Use a real workflow agent in the live API | `app/main.py`, `app/agent/graph.py` | Graph/API flow tests in `tests/test_clarification.py` | Local path verified; checkpoint storage is process-local. |
| Ask request-specific MCQs for missing information | `app/clarification.py`, `app/agent/nodes.py` | Clarification tests in `tests/test_clarification.py` | Local behavior verified; live AIPipe question generation unverified. |
| Require an approved search plan before provider search | `app/agent/nodes.py`, `app/main.py` | Approval and plan-edit graph tests | Local behavior verified. |
| Give AIPipe and LangGraph separate responsibilities | `app/llm.py`, `app/agent/graph.py`, `app/agent/nodes.py` | Graph and mocked model tests | Code boundaries verified; live provider compatibility unverified. |
| Restrict Jooble requests to approved filters and bounded pages | `app/agent/nodes.py`, `app/tools/jooble.py`, `app/config.py` | Tool-call validation and pagination tests | Mocked behavior verified; live Jooble access unverified. |
| Retry only eligible Jooble transport/server failures within a bound | `app/tools/jooble.py`, `app/config.py` | `tests/test_jooble.py` | Mocked retry behavior verified; HTTP 429 is intentionally not retried. |
| Broaden a low-coverage search without weakening location filters | `app/agent/nodes.py`, `app/agent/routing.py` | Broadening test in `tests/test_market_report.py` | Local behavior verified; provider result coverage depends on live data. |
| Deduplicate and validate role/location before metrics | `app/services/deduplication.py`, `app/services/market_report.py`, `app/agent/nodes.py` | Relevance and deduplication tests | Local behavior verified; Jooble snippets can be incomplete. |
| Analyze the verified sample in bounded structured batches | `app/models/__init__.py`, `app/agent/nodes.py`, `app/services/market_report.py` | 250-posting and partial-batch tests | Mocked structured contract verified; live model behavior unverified. |
| Require model findings to cite available evidence | `app/models/__init__.py`, `app/services/market_report.py` | Unknown-evidence and zero-evidence tests | Local validation verified. |
| Report salary/skills/employers conservatively | `app/services/market_report.py`, `app/templates/results.html` | Salary, skills, and report tests | Available snippet metrics verified; missing evidence remains unavailable. |
| Document setup, architecture, fallbacks, and limitations | `README.md`, `docs/` | Manual content review | Present; operators must supply secrets locally and perform live checks. |

## Key controls and limits

- `BATCH_SIZE` is capped at 50; tests exercise multiple batches.
- `MAX_SEARCH_RETRIES` is capped at two related-title searches.
- `MAX_TRANSPORT_RETRIES` is capped at one additional Jooble transport/server
  retry; rate limiting is not retried.
- `MAX_TOOL_CALLS` and `MAX_POSTINGS` bound work per run.
- `MemorySaver` does not provide durable or cross-worker checkpointing.
