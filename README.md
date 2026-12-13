# TalentScout AI

TalentScout AI is a FastAPI application for exploring job-market evidence for a
role and location. It collects a request, asks follow-up questions when important
details are missing, lets the user review a search plan, retrieves Jooble search
results, filters out postings that do not verify the requested role and location,
and produces a report with explicit data limitations.

> **Implementation status:** The live web/API request path is orchestrated directly
> by `app/main.py`. A LangGraph workflow is also defined under `app/agent/`, but
> the FastAPI handlers do not call its graph runner. The LangGraph pipeline should
> therefore be considered a separate, currently unwired workflow—not the agent
> powering the live website.

## What is actually in use?

### Live FastAPI flow

The current website's request path is:

1. The user submits a hiring request through the UI or `POST /api/runs`.
2. The app extracts the role, location, and any supplied country, seniority, or
   work arrangement. If the request is incomplete or generic, it asks up to four
   multiple-choice follow-up questions.
3. A search plan is assembled and returned for review. The user approves it via
   `POST /api/runs/{run_id}/resume`.
4. On approval, the app calls Jooble once, requesting page 1 (up to 50 search
   results). It filters the returned results by role-title terms and provider
   location before calculating market metrics.
5. Salary and skill metrics are extracted deterministically from the verified
   postings. AIPipe is called for a narrative market summary and hiring outlook
   only when at least `MIN_RELEVANT_POSTINGS` verified postings are available.
6. The result includes verified and retrieved counts, evidence links, snippets,
   salary/skill metrics where supported, and data-quality limitations.

```mermaid
flowchart TD
    U[User / browser] --> API[FastAPI: app/main.py]
    API --> START[POST /api/runs]
    START --> Q{Missing or ambiguous details?}
    Q -- Yes --> AIPIPEQ[AIPipe: contextual MCQs]
    AIPIPEQ -->|Unavailable or unusable response| LOCALQ[Local contextual MCQ fallback]
    Q -- No --> PLAN[Build search plan]
    LOCALQ --> ANSWERS[User answers questions]
    ANSWERS --> PLAN
    PLAN --> REVIEW[User reviews and approves plan]
    REVIEW --> JOOBLE[Jooble: one search request, page 1]
    JOOBLE --> FILTER[Verify role title and provider location]
    FILTER --> METRICS[Deterministic salary and keyword-skill extraction]
    METRICS --> ENOUGH{Verified postings meet minimum?}
    ENOUGH -- No --> HONEST[Insufficient-data report; no AIPipe market call]
    ENOUGH -- Yes --> AIPIPEM[AIPipe: evidence-bounded narrative and outlook]
    AIPIPEM -->|Provider or response error| LOCALM[Deterministic summary and outlook fallback]
    ENOUGH -- Yes --> REPORT[Market report with limitations and evidence]
    HONEST --> REPORT
    LOCALM --> REPORT

    subgraph Separate, not wired to the live HTTP flow
      GRAPH[app/agent/graph.py: LangGraph runner]
      GRAPH --> NODES[Intake, clarity, plan, approval, fetch, deduplicate, coverage, analyze, aggregate, brief, validation nodes]
    end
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

AIPipe does **not** search jobs, verify locations or titles, calculate salary
medians, or extract skills in the live route. Those operations are handled by
Jooble and local Python logic. A configured token is not proof that the model
call works: provider access, including available account credits, is required.
`/health` reports whether a token is configured, but does not verify a live
AIPipe request.

### What Jooble does

`app/tools/jooble.py` wraps the Jooble jobs API as a LangChain tool. The current
live FastAPI approval handler calls it directly with the requested role and
location. It requests only the first page, which contains up to 50 results; the
live route does not currently paginate or automatically broaden the search.

The adapter normalizes provider results into fields such as title, employer,
location, short description snippet, publication date, salary, employment type,
source, and source URL. Jooble search results are snippets, not complete job
descriptions, so the app may not have enough text to identify all skills or
requirements.

Before calculating metrics, the live route:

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

Not through the current website/API. `app/agent/graph.py` defines a
`TalentScoutGraph` runner and a StateGraph with nodes for intake, clarity,
clarification, planning, approval, Jooble fetch, deduplication, coverage checks,
search broadening, LLM batch analysis, aggregation, brief generation, and
validation. It also defines graph state, routing, and an in-memory graph
checkpointer.

However, the live request handlers in `app/main.py` do not instantiate or invoke
`get_graph_instance()` or `TalentScoutGraph.run()`. The graph's retry,
broadening, batch-analysis, and checkpoint behavior should not be attributed to
the live website until the graph is deliberately wired into those handlers and
tested end-to-end.

## Fallbacks and data-quality behavior

| Situation | Current behavior |
| --- | --- |
| Request has missing or generic details | Ask up to four contextual MCQs. |
| AIPipe is not configured, errors, or returns unusable questions | Use locally generated contextual MCQs; provider errors are returned as a notice. |
| Jooble credentials are missing or the API request fails | The live approval/search operation fails; live mode does not silently substitute fictional jobs. |
| No postings verify both the requested role and location | Keep verified counts at zero, explain exclusions, and do not infer salary or skills. |
| Fewer than `MIN_RELEVANT_POSTINGS` postings verify | Mark the hiring outlook `insufficient_data` and skip AIPipe market synthesis. |
| AIPipe market analysis fails with enough evidence | Include a warning and use the local summary/outlook fallback; do not present the failed call as AI success. |
| Salary is absent, unparsable, non-annual without a known conversion, or mixed across currencies | Report salary as unavailable rather than inventing a comparable median. |
| Demo mode is enabled | Some status/report responses are canned and AIPipe question generation is disabled. This mode is not a guarantee of an end-to-end offline search: the current approval handler still calls Jooble. |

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
| `AIPIPE_FALLBACK_MODEL` | unset | Defined as a setting, but not currently used by `app/llm.py` to perform model fallback. |
| `JOOBLE_API_KEY` | unset | Required by the Jooble search tool for live search. |
| `ENABLE_DEMO_MODE` | `false` | Enables canned behavior in some endpoints and disables AI question generation; not a full offline substitute for Jooble. |
| `MIN_RELEVANT_POSTINGS` | `30` | Minimum verified sample before the live route requests AIPipe market synthesis or gives a directional outlook. |
| `TARGET_POSTINGS` | `100` | Included in the search-plan data; the current live route still requests only Jooble page 1 (up to 50 results). |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Used by the AIPipe client. The Jooble wrapper currently uses its own 30-second timeout. |
| `APP_ENV` | `development` | Environment label exposed by health/config responses. |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `7860` | Application settings; the Uvicorn command above explicitly supplies its host and port. |
| `SESSION_SECRET` | development placeholder | Present in settings, but the current app does not wire authentication/session middleware around it. |
| `MAX_POSTINGS`, `MAX_SEARCH_RETRIES`, `MAX_CLARIFICATION_ROUNDS`, `BATCH_SIZE`, `MAX_CONCURRENT_BATCHES`, `MAX_TOOL_CALLS` | See `.env.example` | Graph/workflow tuning settings; most do not control the current direct FastAPI search path. |
| `CHECKPOINT_DB_PATH` | `./data/checkpoints.sqlite` | Configured path setting. The live FastAPI run store is in memory and does not persist runs to this database. |

Keep `.env` private. `.env.example` contains placeholders only and is safe to
copy as a starting point.

## API and user flow

### Typical browser flow

1. Open `/` and submit a role/location request (for example,
   `Data Analyst, Bangalore, India`).
2. Answer any clarification questions shown.
3. Review the search plan and approve it.
4. Review the results page, verified-vs-retrieved counts, evidence links, and
   limitations.

The search-plan `edit` action currently leaves the plan pending; do not assume
it supports arbitrary plan mutation. Rejecting a plan does not launch a search.

### Main API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Main web interface |
| `GET` | `/health` | Configuration/status information; does not make live provider health checks |
| `GET` | `/ready` | Readiness placeholder; currently always returns `503` |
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
│   ├── main.py                 # Live FastAPI routes and direct report workflow
│   ├── config.py               # Environment-backed settings
│   ├── llm.py                  # AIPipe/OpenRouter-compatible LLM client
│   ├── clarification.py        # MCQ generation, validation, local fallback
│   ├── agent/
│   │   ├── graph.py            # Separate LangGraph runner (not wired to HTTP flow)
│   │   ├── nodes.py            # LangGraph workflow nodes
│   │   ├── routing.py          # LangGraph conditional routing
│   │   └── state.py            # Typed graph/run state
│   ├── models/
│   │   └── __init__.py         # Pydantic report and data models
│   ├── services/               # Reusable evidence, salary, skills, demand,
│   │                           # export, and deduplication helpers
│   ├── tools/
│   │   └── jooble.py           # Jooble API adapter exposed as a LangChain tool
│   ├── templates/              # Jinja HTML pages
│   └── static/                 # Browser JavaScript and CSS
├── tests/
│   └── test_clarification.py   # Focused behavior and report regressions
├── data/                       # Runtime directory created by settings; not source data
├── .env.example                # Safe configuration template
├── .gitignore                  # Excludes local credentials, caches, and runtime data
└── pyproject.toml              # Package metadata, dependencies, and pytest settings
```

## Runtime limitations and deployment notes

- Run records are kept in the module-level in-memory `_run_store`. Restarting
  the process loses them; separate worker processes do not share them. Use a
  persistent, shared store before deploying multiple workers or relying on
  long-lived runs.
- The configured SQLite checkpoint path is not used by the live FastAPI run
  flow. The separate LangGraph runner uses an in-memory checkpointer when
  enabled.
- Live search currently makes one Jooble request for one page. Settings for
  graph retries, broadening, and batched analysis do not mean the live UI
  automatically fetches more pages.
- `/health` exposes whether credentials are configured, not whether external
  services are reachable. AIPipe verification is explicitly reported as
  unperformed, and `/ready` is currently a placeholder that returns `503`.
- The app is designed for local development and evidence inspection. Before
  public production use, add authentication, durable run storage, provider
  health checks, and operational monitoring.
