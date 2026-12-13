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
2. LangGraph parses it and asks up to four follow-up questions when important
   fields are missing. The graph checkpoint pauses until answers arrive.
3. LangGraph builds a deterministic search plan and pauses for human approval.
4. On approval, the graph calls Jooble for the requested pages (50 results per
   page, bounded by `TARGET_POSTINGS`, `MAX_POSTINGS`, and `MAX_TOOL_CALLS`).
5. Graph nodes deduplicate results, verify role and location, compute evidence-
   based metrics, and validate the report before returning it.
6. AIPipe supplies contextual questions and—only when enough verified postings
   exist—an evidence-bounded narrative. It does not orchestrate the workflow.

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
                         | Jooble paginated     |
                         | job search           |
                         +-----------+----------+
                                     |
                                     v
                         +-----------+----------+
                         | Deduplicate + verify |
                         | role and location    |
                         +-----------+----------+
                                     |
                                     v
                         +-----------+----------+
                         | Deterministic metrics|
                         +-----------+----------+
                                     |
                        +------------+------------+
                        | Enough verified evidence?|
                        +------+------------------+
                               | yes          | no
                               v              v
                     +---------+-------+  +---+----------------+
                     | AIPipe market   |  | Insufficient-data  |
                     | narrative       |  | report / fallback  |
                     +---------+-------+  +---+----------------+
                               |              |
                               +-------+------+
                                       v
                         +-------------+----------+
                         | Validate + return      |
                         | evidence-backed report |
                         +------------------------+
```

### What AIPipe does

AIPipe is an OpenRouter-compatible LLM gateway, configured in `app/llm.py` with
the `AIPIPE_TOKEN` and `AIPIPE_MODEL` environment variables. In the live
FastAPI flow, it has two uses:

- **Clarification questions:** When a request is missing or underspecifies role,
  location/country, seniority, or work arrangement, AIPipe may generate
  request-specific MCQs. The response is parsed and restricted to supported
  fields and bounded option counts.
- **Market narrative:** When the number of role-and-location-verified postings
  reaches `MIN_RELEVANT_POSTINGS` (30 by default), AIPipe may summarize the
  supplied evidence and suggest a hiring outlook. It receives up to 12 posting
  summaries and is instructed not to invent missing facts.

AIPipe does **not** control graph routing, pause for user approval, search jobs,
verify locations or titles, or calculate salary medians. Those responsibilities
belong to LangGraph, Jooble, and deterministic Python nodes. A configured token
is not proof that a model call works: provider access and available account
credits are required. `/health` reports whether a token is configured, but does
not verify a live AIPipe request.

### What Jooble does

`app/tools/jooble.py` wraps the Jooble jobs API as a LangChain tool. The
LangGraph fetch node calls it with the approved role, location, and page number.
It can request multiple pages (up to 50 results per page), bounded by the
configured target, maximum posting count, and tool-call limit. It does not
broaden the requested location.

The adapter normalizes provider results into fields such as title, employer,
location, short description snippet, publication date, salary, employment type,
source, and source URL. Jooble search results are snippets, not complete job
descriptions, so the app may not have enough text to identify all skills or
requirements.

Before calculating metrics, the graph:

- Checks the provider's location label against the requested area. Bangalore
  and Bengaluru, and Mumbai and Bombay, are recognized as aliases.
- Checks that meaningful terms from the requested role appear in the posting
  title.
- Keeps raw retrieved samples visible while marking unverified results as
  excluded; excluded postings do not contribute to market metrics.

The report does not infer a salary or skill when the verified snippets do not
support one. Salary values are annualized only when a period can be identified;
a median is reported only for comparable annual values in one currency. No
currency conversion is performed.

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
  and evidence-grounded market narrative.
- **Jooble:** external job-search data source.
- **Python report nodes:** deduplication, role/location verification, metrics,
  fallbacks, and output validation.

## Fallbacks and data-quality behavior

| Situation | Current behavior |
| --- | --- |
| Request has missing or generic details | Ask up to four contextual MCQs. |
| AIPipe is not configured, errors, or returns unusable questions | Use locally generated contextual MCQs; provider errors are returned as a notice. |
| Jooble credentials are missing or the API request fails | The graph marks the run failed with an explicit error; live mode does not substitute fictional jobs. |
| No postings verify both the requested role and location | Keep verified counts at zero, explain exclusions, and do not infer salary or skills. |
| Fewer than `MIN_RELEVANT_POSTINGS` postings verify | Mark the hiring outlook `insufficient_data` and skip AIPipe market synthesis. |
| AIPipe market analysis fails with enough evidence | Include a warning and use the local summary/outlook fallback; do not present the failed call as AI success. |
| Salary is absent, unparsable, non-annual without a known conversion, or mixed across currencies | Report salary as unavailable rather than inventing a comparable median. |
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

## Configuration

Settings are loaded from `.env` and environment variables by `app/config.py`.
Names are case-insensitive.

| Variable | Default | Purpose / current use |
| --- | --- | --- |
| `AIPIPE_TOKEN` | unset | AIPipe authentication. Without it, clarification uses local questions and market synthesis cannot run. |
| `AIPIPE_MODEL` | `openai/gpt-4.1-nano` | Model selected by the AIPipe client. |
| `JOOBLE_API_KEY` | unset | Required by the Jooble search tool for live search. |
| `ENABLE_DEMO_MODE` | `false` | Runs the same graph with provider calls skipped and no synthetic postings. |
| `MIN_RELEVANT_POSTINGS` | `30` | Minimum verified sample before the graph requests AIPipe market synthesis or assigns a directional outlook. |
| `TARGET_POSTINGS` | `100` | Desired number of Jooble summaries; the graph requests enough 50-result pages, subject to the maximum limits. |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Used by the AIPipe client. The Jooble wrapper currently uses its own 30-second timeout. |
| `APP_ENV` | `development` | Environment label exposed by health/config responses. |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `7860` | Application settings; the Uvicorn command above explicitly supplies its host and port. |
| `MAX_POSTINGS` | `300` | Upper bound on retained Jooble summaries. |
| `MAX_CLARIFICATION_ROUNDS` | `2` | Maximum times the graph may request unanswered clarification fields. |
| `MAX_TOOL_CALLS` | `12` | Upper bound on Jooble page requests per run. |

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
- Salary disclosure and comparable median, when supported
- Keyword-extracted skills, when found in verified title/snippet text
- Source links, sample snippets, and explicit data limitations

Jooble's snippet coverage is limited. An empty skill list or unavailable salary
means the verified evidence did not support those metrics; the app does not
fill gaps with guessed values. The default outlook threshold is a configurable
sample-size gate, not a statistical guarantee.

## Project structure

```text
.
├── app/
│   ├── main.py                 # FastAPI handlers that start/resume graph runs
│   ├── config.py               # Environment-backed settings
│   ├── llm.py                  # AIPipe/OpenRouter-compatible LLM client
│   ├── clarification.py        # MCQ generation, validation, local fallback
│   ├── agent/
│   │   ├── graph.py            # Active LangGraph runtime and in-memory checkpointer
│   │   ├── nodes.py            # Workflow, provider, and report nodes
│   │   ├── routing.py          # Conditional workflow routing
│   │   └── state.py            # Typed graph/run state
│   ├── models/
│   │   └── __init__.py         # Legacy report schemas; graph uses state.py
│   ├── services/
│   │   ├── market_report.py    # Live evidence filters, metrics, and report builder
│   │   ├── deduplication.py    # Posting fingerprint helper
│   │   └── salary.py           # Legacy salary engine; not used by live reports
│   ├── tools/
│   │   └── jooble.py           # Jooble API adapter exposed as a LangChain tool
│   ├── templates/              # Jinja HTML pages
│   └── static/                 # Browser JavaScript and CSS
├── tests/
│   └── test_clarification.py   # Focused behavior and report regressions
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
