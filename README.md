# TalentScout AI

Evidence-driven talent market analysis built with FastAPI and LangGraph.

## Features

- Hiring-request clarification and search-plan review
- Context-aware multiple-choice follow-up questions
- Live job search through the Jooble API
- Posting deduplication and search coverage checks
- Deterministic salary, skill, demand, and evidence summaries
- JSON and Markdown report exports
- HTML dashboard and REST API

## Run locally

```powershell
cd talentscout-ai
Copy-Item .env.example .env
python -m pip install -e .
python -m uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`.

Configure `AIPIPE_TOKEN` for LLM-backed analysis and `JOOBLE_API_KEY` for live
job search. Demo mode can be enabled with `ENABLE_DEMO_MODE=true`.
Live AIPipe analysis requires available OpenRouter credits; a provider error is
shown in the questionnaire or report rather than being presented as success.

## API

- `GET /health`
- `GET /api/config`
- `POST /api/runs`
- `GET /api/runs/{run_id}`
- `POST /api/runs/{run_id}/resume`
- `GET /api/runs/{run_id}/report/json`
- `GET /api/runs/{run_id}/report/markdown`
