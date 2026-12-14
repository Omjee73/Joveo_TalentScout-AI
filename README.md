# TalentScout AI

TalentScout AI is a FastAPI application for exploring job-market evidence for a
role and location. It collects a request, asks follow-up questions when important
details are missing, lets the user review a search plan, retrieves Jooble search
results, filters out postings that do not verify the requested role and location,
and produces a report with explicit data limitations.

> **Architecture:** LangGraph coordinates the live request workflow and pauses
> safely for clarification and plan approval. AIPipe is the LLM provider used by
> selected graph nodes. Jooble supplies job-posting evidence. These components
> have separate responsibilities.

## What is actually in use?

### Live FastAPI flow

The current website's request path is:

1. The user submits a hiring request through the UI or `POST /api/runs`.
2. LangGraph parses it and asks up to three context-specific MCQs per
   clarification round (at most `MAX_CLARIFICATION_ROUNDS` rounds). The graph
   pauses until answers arrive; vague role/location answers are not accepted.
3. LangGraph builds a deterministic search plan and pauses for human approval.
4. On approval, AIPipe may request Jooble pages through a bound `search_jobs`
   tool. LangGraph validates every call against the approved query, location,
   page sequence, and per-run limits before executing Jooble. If AIPipe is
   unavailable or does not issue a valid call, Python uses the same bounded
   tool directly with the approved query and location and records a warning.
5. Graph nodes deduplicate results, verify role/location/work arrangement/date,
   and check evidence coverage. If coverage is low, they may search up to
   `MAX_SEARCH_RETRIES` pre-approved related titles without relaxing location.
6. AIPipe analyzes every verified posting in structured batches (at most
   `BATCH_SIZE`, capped at 50). Python aggregates salary, employer, recency, and
   skill metrics over the complete verified set, then validates the evidence-
   linked report before returning it.

The flowchart uses a plain-text diagram so it remains visible in GitHub and
Markdown viewers that do not render Mermaid:

```text
                         +----------------------+
                         | User / browser / API |
                         +----------+-----------+
                                    |
                                    v
                         +----------+-----------+
                         | FastAPI run endpoint |
                         +----------+-----------+
                                    |
                                    v
                         +----------+-----------+
                         | LangGraph: intake    |
                         +----------+-----------+
                                    |
                                    v
                         +----------+-----------+
                         | Missing details?     |
                         +----+-------------+---+
                              | yes         | no
                              v             |
                  +-----------+---------+   |
                  | AIPipe MCQs or      |   |
                  | local MCQ fallback  |   |
                  +-----------+---------+   |
                              | answers    |
                              +------+------+
                                     v
                         +-----------+----------+
                         | Build search plan    |
                         +-----------+----------+
                                     |
                                     v
                         +-----------+----------+
                         | Approval interrupt   |
                         +-----------+----------+
                                     | approved
                                     v
                         +-----------+----------+
                         | AIPipe tool request  |
                         | LangGraph validates  |
                         | Jooble paginated     |
                         +-----------+----------+
                                     |
                                     v
                         +-----------+----------+
                         | Deduplicate + verify |
                         | role and location    |
                         +-----------+----------+
                                     |
                                     v
                         +-----------+-----------+
                         | Coverage sufficient?  |
                         +-----+-------------+---+
                               | no          | yes/limit reached
                               v             |
                    +----------+----------+  |
                    | Broaden vetted role |  |
                    | keep other filters  |  |
                    +----------+----------+  |
                               |             |
                               +-----> fetch |
                                             v
                         +-----------+-----------+
                         | AIPipe structured    |
                         | batches (all evidence)|
                         +-----------+-----------+
                                     |
                                     v
                         +-----------+-----------+
                         | Python metrics +      |
                         | evidence validation   |
                         +-----------+-----------+
                                     |
                                     v
                         +-------------+----------+
                         | Validate + return      |
                         | evidence-backed report |
                         +------------------------+
```

### What AIPipe does

AIPipe is an OpenRouter-compatible LLM gateway, configured in `app/llm.py` with
the `AIPIPE_TOKEN` and `AIPIPE_MODEL` environment variables. In the live FastAPI
flow, it has three model-assisted responsibilities:

- **Clarification questions:** When role, location/country, seniority, or work
  arrangement is missing or ambiguous, AIPipe may generate request-specific
  MCQs. The response is parsed, restricted to fields actually missing, and
  limited to three questions per round. Local fallback questions are available.
- **Jooble tool selection:** After approval, AIPipe can request pages from the
  bound `search_jobs` tool. LangGraph—not the model—enforces the user's approved
  keywords/location, sequential page limit, posting limit, and tool-call limit.
  Jooble results are returned to the model as tool messages; AIPipe cannot
  directly change filters or issue arbitrary HTTP requests. If AIPipe cannot
  complete this step, Python runs the same tool directly with those exact
  approved values; this fallback still requires Jooble credentials and access.
- **Market findings:** All verified postings are sent to AIPipe in structured
  batches of at most `BATCH_SIZE` (maximum 50). Each model finding must cite
  evidence IDs from its batch. Invalid citations or failed batches are excluded
  and reduce reported analysis coverage.

AIPipe does **not** control graph routing, pause for user approval, verify
locations or titles, or calculate salary/employer/skill aggregates. Those
responsibilities belong to LangGraph and deterministic Python nodes. A
configured token is not proof that a model call works: provider access and
available account credits are required. `/health` reports whether a token is
configured, but does not verify a live AIPipe request.

### What Jooble does

`app/tools/jooble.py` wraps the Jooble jobs API as a LangChain tool. The
LangGraph fetch node calls it with the approved role, location, and page number.
It can request multiple pages (up to 50 results per page), bounded by the
configured target, maximum posting count, and tool-call limit. It does not
broaden the requested location.

The adapter normalizes provider results into fields such as stable provider job
ID, title, employer, location, short description snippet, salary, employment
type, source, source URL, and `last_updated_at`. Jooble's `updated` value is not
treated as a publication date. Search results are snippets, not complete job
descriptions, so the app may not have enough text to identify all skills or
requirements.

Before calculating metrics, the graph:

- Checks the provider's location label against the requested area. Bangalore
  and Bengaluru, and Mumbai and Bombay, are recognized as aliases.
- Checks that meaningful terms from the requested role appear in the posting
  title.
- Enforces the approved work arrangement and known date range using provider
  snippets and the provider's last-updated date where available.
- Retries transient Jooble transport/server failures within a configured bound;
  HTTP 429 is not retried. Credentials are excluded from error messages.
- Keeps raw retrieved samples visible while marking unverified results as
  excluded; excluded postings do not contribute to market metrics.

The report does not infer a salary or skill when the verified snippets do not
support one. Salary figures are normalized to an annual basis using stated
hourly/weekly/monthly assumptions; comparisons include one currency only and do
not perform currency conversion. It reports percentile ranges, disclosure rate,
skill counts with evidence IDs, named employers, last-updated recency, and
analysis coverage where supported.

### Is the LangGraph agent running?

Yes. `POST /api/runs` creates a `GraphState` and starts
`TalentScoutGraph.run()` using the run ID as its checkpoint thread ID.
`POST /api/runs/{run_id}/resume` resumes that same thread using LangGraph's
`Command(resume=...)`. The graph runs intake, clarity assessment, clarification,
planning, human approval, paginated Jooble fetch, deduplication and relevance
checks, evidence sufficiency checks, analysis, aggregation, report generation,
and report validation.

Clarification and plan approval are real LangGraph interrupts, not API-only
status flags. The active application uses LangGraph's `MemorySaver` checkpointer;
it supports pauses across requests while this process is running, but it does
not persist checkpoints across a server restart.

LangGraph and AIPipe do different jobs:

- **LangGraph:** workflow control, state, branching, checkpoints, and human
  interrupts.
- **AIPipe:** language-model calls made by selected nodes—for contextual MCQs
  and evidence-grounded findings, plus bounded requests to the approved Jooble
  tool.
- **Jooble:** external job-search data source.
- **Python report nodes:** deduplication, role/location verification, metrics,
  fallbacks, and output validation.

## Design choices and trade-offs

- **LangGraph instead of a single route handler:** clarification and plan
  approval pause the run, then resume the same typed state. A plain function
  chain would be smaller but would duplicate checkpoint and resume behavior.
- **AIPipe tool calling instead of model-owned HTTP:** the model can request
  only `search_jobs`; Python verifies the exact approved query, location, page
  order, and limits before Jooble is called.
- **Structured, bounded analysis instead of unconstrained report generation:**
  each batch returns typed findings with evidence IDs. Python calculates totals
  and salary/skill/employer metrics so model text cannot invent those counts.
- **Jooble evidence without synthetic fallbacks:** when the provider is
  unavailable, the run reports failure or partial data rather than fabricating
  job postings.
- **In-memory checkpointing for local use:** `MemorySaver` is simple to run
  locally, but production or multi-worker deployments need a persistent,
  shared checkpointer and authentication.
- **Explicit salary annualization:** hourly, weekly, and monthly amounts use
  fixed 2,080-hour, 52-week, and 12-month conversions. These assumptions are
  shown in the report; local schedules, benefits, and exchange rates are not
  inferred.

## Fallbacks and data-quality behavior

| Situation | Current behavior |
| --- | --- |
| Request has missing or generic details | Ask at most three contextual MCQs per round; repeat only while required details remain missing and the round cap allows it. |
| AIPipe is not configured, errors, or returns unusable questions | Use locally generated contextual MCQs; filter model questions to fields actually missing and show provider errors as a notice. |
| AIPipe is unavailable or does not issue a valid search tool call | Call the Jooble tool directly with the unchanged approved query/location and the same page/tool limits; include a warning in the report. Jooble still must be configured and reachable. |
| User gives a vague role or location | Do not accept it as a search constraint; ask again within the clarification limit, then fail explicitly if no specific role/location is available. |
| Jooble times out or returns a server error | Retry within `MAX_TRANSPORT_RETRIES`; retain earlier results and report a warning if a later page fails. |
| Jooble returns HTTP 429 | Do not retry; explain that the provider request limit may be exhausted. |
| Jooble credentials are missing or the API request fails | The graph marks the run failed with an explicit error; live mode does not substitute fictional jobs. |
| Search coverage is below `MIN_RELEVANT_POSTINGS` | Try up to `MAX_SEARCH_RETRIES` pre-approved related job titles, keeping the location and other filters fixed. |
| No postings verify both the requested role and location | Keep verified counts at zero, explain exclusions, and do not infer salary, skills, demand, or outlook. |
| Fewer than `MIN_RELEVANT_POSTINGS` postings verify | Still analyze available evidence, but report hiring outlook as `insufficient_data`. |
| One or more AIPipe analysis batches fail | Exclude failed batches from analyzed coverage; report warnings and withhold the overall outlook unless all verified postings were analyzed. |
| Salary is absent, unparsable, or currencies are mixed | Report salary as unavailable rather than inventing a comparable median or converting currencies. |
| Demo mode is enabled | The graph still runs, but it skips AIPipe-generated questions and Jooble search. No synthetic postings are inserted; the report explains that evidence is unavailable. |

The current default `MIN_RELEVANT_POSTINGS` is 30. A small or mismatched Jooble
sample is a data-quality limitation, not evidence that the whole market has no
jobs.

## Requirements and local setup

- Python 3.11 or newer
- A Jooble API key for live job search
- An AIPipe token and an account with model access/credits for LLM-generated
  questions and market narratives

From the project root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Edit `.env` locally and set the credentials. Do not commit `.env` or paste
credentials into source files:

```dotenv
AIPIPE_TOKEN=your_aipipe_token
AIPIPE_MODEL=openai/gpt-4.1-nano
JOOBLE_API_KEY=your_jooble_api_key
ENABLE_DEMO_MODE=false
```

Start the application:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The interactive API
documentation is available at `/api/docs`; ReDoc is at `/api/redoc`.

To run the tests:

```powershell
python -m pytest -q
```

The [`samples/`](./samples/) directory contains offline graph runs for one
clear request and one ambiguous request. They exercise the graph pauses without
calling providers; their zero-posting reports are not live market results.

## Configuration

Settings are loaded from `.env` and environment variables by `app/config.py`.
Names are case-insensitive.

| Variable | Default | Purpose / current use |
| --- | --- | --- |
| `AIPIPE_TOKEN` | unset | AIPipe authentication. Without it, clarification uses local questions and market synthesis cannot run. |
| `AIPIPE_MODEL` | `openai/gpt-4.1-nano` | Model selected by the AIPipe client. |
| `JOOBLE_API_KEY` | unset | Required by the Jooble search tool for live search. |
| `ENABLE_DEMO_MODE` | `false` | Runs the same graph with provider calls skipped and no synthetic postings. |
| `MIN_RELEVANT_POSTINGS` | `30` | Minimum verified sample before assigning a directional hiring outlook. Evidence analysis may still run below this threshold. |
| `TARGET_POSTINGS` | `100` | Desired number of Jooble summaries; the graph requests enough 50-result pages, subject to the maximum limits. |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Per-request timeout for AIPipe and Jooble. |
| `APP_ENV` | `development` | Environment label exposed by health/config responses. |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `7860` | Application settings; the Uvicorn command above explicitly supplies its host and port. |
| `MAX_POSTINGS` | `300` | Upper bound on retained Jooble summaries. |
| `MAX_CLARIFICATION_ROUNDS` | `2` | Maximum times the graph may request unanswered clarification fields. |
| `MAX_TOOL_CALLS` | `12` | Upper bound on Jooble page requests per run. |
| `MAX_SEARCH_RETRIES` | `2` | Maximum coverage-driven searches using approved related titles. |
| `BATCH_SIZE` | `50` | Maximum verified postings sent to AIPipe in one structured analysis call (hard-capped at 50). |
| `MAX_TRANSPORT_RETRIES` | `1` | Additional Jooble retries for timeouts, connection failures, and server errors; HTTP 429 is never retried. |

Keep `.env` private. `.env.example` contains placeholders only and is safe to
copy as a starting point.

## API and user flow

### Typical browser flow

1. Open `/` and submit a role/location request (for example,
   `Data Analyst, Bangalore, India`).
2. Answer any clarification questions shown.
3. Review the search plan; edit supported fields if needed, then approve it.
4. Review the results page, verified-vs-retrieved counts, evidence links, and
   limitations.

Editing role, geographic constraint, country code, seniority, work arrangement,
or target posting count saves the revised plan and returns it for approval.
Rejecting a plan does not launch a search.

### Main API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Main web interface |
| `GET` | `/health` | Configuration/status information; does not make live provider health checks |
| `GET` | `/ready` | Configuration readiness (does not call external providers) |
| `GET` | `/api/config` | Non-secret runtime configuration |
| `POST` | `/api/runs` | Start a run with JSON such as `{"request":"Data Analyst, Bangalore, India"}` |
| `GET` | `/api/runs/{run_id}` | Get current run status, questions, plan, or stored result |
| `POST` | `/api/runs/{run_id}/resume` | Submit clarification answers or a plan action (`approve`, `edit`, `reject`) |
| `GET` | `/api/runs/{run_id}/report.json` | Get the stored JSON report |
| `GET` | `/api/runs/{run_id}/report.md` | Get a Markdown summary |
| `GET` | `/api/runs/{run_id}/events` | Get lightweight run-status events |
| `GET` | `/api/examples/{scenario}` | Get an example request |
| `GET` | `/api/docs` | Swagger UI |
| `GET` | `/api/redoc` | ReDoc |

Example request:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:7860/api/runs `
  -ContentType "application/json" `
  -Body '{"request":"Data Analyst, Bangalore, India"}'
```

The response contains a `run_id` and either clarification `questions` or a
`search_plan`. Use that ID to poll the run and submit answers/approval to the
resume endpoint. For clarification, answer fields use the question field IDs
such as `seniority` or `work_arrangement`; for approval, send
`{"answers":{"action":"approve"}}`.

## Reports and interpretation

The JSON report distinguishes:

- Raw Jooble summaries retrieved
- Results with a verified location
- Results with both verified role and location (the metric sample)
- Distinct employers, when present
- Salary disclosure, annualized median, and middle-50 range, when supported
- Keyword-extracted skill counts, denominators, and evidence IDs
- Named employers, last-updated recency, and AIPipe batch-analysis coverage
- Source links, sample snippets, and explicit data limitations

Jooble's snippet coverage is limited. An empty skill list or unavailable salary
means the verified evidence did not support those metrics; the app does not
fill gaps with guessed values. The default outlook threshold is a configurable
sample-size gate, not a statistical guarantee.

## Project structure

```text
.
├── app/
│   ├── main.py                 # FastAPI handlers for starting and resuming runs
│   ├── config.py               # Environment-backed, bounded settings
│   ├── llm.py                  # AIPipe/OpenRouter-compatible LLM client
│   ├── clarification.py        # MCQ validation, fallback, and vague-answer checks
│   ├── agent/
│   │   ├── graph.py            # Active LangGraph runtime and in-memory checkpointer
│   │   ├── nodes.py            # Workflow, tool orchestration, metrics, and report
│   │   ├── routing.py          # Conditional clarification, coverage, and retry routes
│   │   └── state.py            # Typed graph/run state
│   ├── models/__init__.py      # Structured batch and validated brief schemas
│   ├── services/
│   │   ├── market_report.py    # Evidence validation, metrics, and report builder
│   │   └── deduplication.py    # Stable provider/URL/content fingerprints
│   ├── tools/jooble.py         # Bounded Jooble API adapter and LangChain tool
│   ├── templates/              # Jinja HTML pages
│   └── static/                 # Browser JavaScript and CSS
├── tests/
│   ├── test_clarification.py   # MCQ and end-to-end graph regressions
│   ├── test_market_report.py   # Batching, evidence, salary, and report tests
│   └── test_jooble.py          # Provider normalization and bounded retry tests
├── samples/                    # Clear and ambiguous offline run examples
├── docs/
│   ├── ASSESSMENT_COMPLIANCE.md
│   ├── TEST_RESULTS.md
│   ├── REQUIREMENT_TRACEABILITY.md
│   ├── AGENT_FLOW.md
│   ├── INTERVIEW_READINESS.md
│   └── FINAL_SUBMISSION_CHECKLIST.md
├── .env.example                # Safe configuration template
├── .gitignore                  # Excludes local credentials, caches, and runtime data
└── pyproject.toml              # Package metadata, dependencies, and pytest settings
```

## Runtime limitations and deployment notes

- LangGraph checkpoints use `MemorySaver`. Restarting the process loses paused
  runs; separate worker processes do not share checkpoints. Use a persistent,
  shared checkpointer before deploying multiple workers or relying on
  long-lived runs.
- The graph paginates Jooble results toward `TARGET_POSTINGS`, subject to
  `MAX_POSTINGS` and `MAX_TOOL_CALLS`. It deliberately does not relax location
  filters to inflate the sample.
- `/health` and `/ready` expose configuration readiness, not whether external
  services are reachable. AIPipe verification is explicitly reported as
  unperformed.
- The app is designed for local development and evidence inspection. Before
  public production use, add authentication, durable run storage, provider
  health checks, and operational monitoring.
