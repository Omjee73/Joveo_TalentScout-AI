"""FastAPI application backed by the resumable LangGraph workflow."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from app.agent.graph import get_graph_instance
from app.agent.nodes import validate_search_plan_edits
from app.agent.state import GraphState, SearchStatus
from app.config import get_settings
from app.services.market_report import (
    analyze_market_with_aipipe as _analyze_market_with_aipipe,
    data_limitations as _data_limitations,
    extract_top_skills as _extract_top_skills,
    matches_requested_location as _matches_requested_location,
    matches_requested_role as _matches_requested_role,
    parse_salary_observations as _parse_salary_observations,
    salary_currency_symbol as _salary_currency_symbol,
    salary_summary as _salary_summary,
)


_APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(_APP_DIR / "templates"))
app = FastAPI(
    title="TalentScout AI",
    description="Evidence-Driven Talent Market Intelligence",
    version="0.2.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)
app.mount(
    "/static",
    StaticFiles(directory=str(_APP_DIR / "static")),
    name="static",
)

_logger = logging.getLogger(__name__)


def _graph():
    return get_graph_instance(demo_mode=get_settings().enable_demo_mode)


def _load_run_state(run_id: str) -> GraphState | None:
    return _graph().get_state(run_id)


def _status_for_state(state: GraphState) -> str:
    if state.awaiting_input == "clarification":
        return "awaiting_clarification"
    if state.awaiting_input == "approval":
        return "search_plan_pending"
    if state.run_status == SearchStatus.REJECTED:
        return "rejected"
    if state.run_status == SearchStatus.FAILED:
        return "failed"
    if state.run_status == SearchStatus.COMPLETED:
        return (
            "completed_with_warnings"
            if state.final_brief.get("warnings") or state.errors
            else "completed"
        )
    return "running"


def _run_response(state: GraphState) -> dict[str, Any]:
    status = _status_for_state(state)
    response: dict[str, Any] = {
        "run_id": state.run_id,
        "status": status,
        "progress_steps": state.run_notes,
    }
    if status == "awaiting_clarification":
        response["questions"] = state.clarification_questions
        if state.clarification_warning:
            response["notice"] = state.clarification_warning
    if status == "search_plan_pending" and state.search_plan is not None:
        response["search_plan"] = state.search_plan.model_dump(mode="json")
    if state.final_brief:
        response["brief"] = state.final_brief
    if state.errors:
        response["errors"] = state.errors
        if status == "failed":
            response["error"] = state.errors[-1]
    if state.warnings:
        response["warnings"] = state.warnings
    return response


def _sanitize_brief(brief: dict[str, Any]) -> dict[str, Any]:
    safe_keys = {
        "market_summary",
        "insights",
        "suggested_job_title",
        "recommended_salary_band",
        "top_skills",
        "hiring_outlook",
        "outlook_explanation",
        "questions_answers",
        "search_attempts",
        "broadening_decisions",
        "postings_analyzed",
        "assumptions_and_limitations",
        "source_references",
        "data_retrieval_timestamp",
    }
    return {key: value for key, value in brief.items() if key in safe_keys}


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    get_graph_instance(demo_mode=settings.enable_demo_mode)
    yield


app.router.lifespan_context = lifespan


@app.get("/", include_in_schema=False)
async def root(request: Request) -> HTMLResponse:
    settings = get_settings()
    examples = [
        "Data Analyst, Bangalore",
        "Engineer, Texas",
        "Backend Developer, London",
    ]
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "app_name": "TalentScout AI",
            "app_description": "Evidence-Driven Talent Market Intelligence",
            "api_available": not settings.enable_demo_mode,
            "model": settings.ai_pipe_model,
            "demo_mode": settings.enable_demo_mode,
            "examples": [] if settings.enable_demo_mode else examples,
        },
    )


@app.get("/health", include_in_schema=True)
async def health_check() -> JSONResponse:
    settings = get_settings()
    return JSONResponse(
        content={
            "status": (
                "healthy"
                if settings.enable_demo_mode or settings.jooble_app_key
                else "degraded"
            ),
            "app_env": settings.app_env,
            "model": settings.ai_pipe_model,
            "aipipe_configured": bool(settings.ai_pipe_token),
            "aipipe_verified": False,
            "aipipe_warning": "Live model verification has not been performed.",
            "jooble_configured": bool(settings.jooble_app_key),
            "demo_mode": settings.enable_demo_mode,
        }
    )


@app.get("/ready", include_in_schema=True)
async def readiness_check() -> JSONResponse:
    settings = get_settings()
    ready = settings.enable_demo_mode or bool(settings.jooble_app_key)
    return JSONResponse(
        content={
            "ready": ready,
            "aipipe_configured": bool(settings.ai_pipe_token),
            "aipipe_verified": False,
            "jooble_configured": bool(settings.jooble_app_key),
            "demo_mode": settings.enable_demo_mode,
        },
        status_code=200 if ready else 503,
    )


@app.get("/api/config", include_in_schema=True)
async def get_config() -> JSONResponse:
    settings = get_settings()
    return JSONResponse(
        content={
            "app_env": settings.app_env,
            "app_host": settings.app_host,
            "app_port": settings.app_port,
            "model": settings.ai_pipe_model,
            "target_postings": settings.target_postings,
            "min_relevant_postings": settings.min_relevant_postings,
            "max_postings": settings.max_postings,
            "max_clarification_rounds": settings.max_clarification_rounds,
            "request_timeout_seconds": settings.request_timeout_seconds,
            "max_tool_calls": settings.max_tool_calls,
            "enable_demo_mode": settings.enable_demo_mode,
        }
    )


@app.post("/api/runs", include_in_schema=True)
async def start_run(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as error:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from error
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    request_text = str(body.get("request", "")).strip()
    if not request_text:
        raise HTTPException(status_code=400, detail="Hiring request is required")

    run_id = str(uuid4())
    state = GraphState(run_id=run_id, original_request=request_text)
    try:
        state = await run_in_threadpool(_graph().run, state, run_id)
    except Exception as error:
        _logger.exception("Could not start LangGraph run %s", run_id)
        raise HTTPException(
            status_code=500,
            detail=f"LangGraph could not start this run ({type(error).__name__}).",
        ) from error

    return JSONResponse(content=_run_response(state), status_code=201)


@app.get("/api/runs/{run_id}", include_in_schema=True)
async def get_run_status(run_id: str) -> JSONResponse:
    state = _load_run_state(run_id)
    if state is None:
        return JSONResponse(
            content={
                "run_id": run_id,
                "status": "not_found",
                "message": "Run state is not available in this process.",
            }
        )
    return JSONResponse(content=_run_response(state))


@app.post("/api/runs/{run_id}/resume", include_in_schema=True)
async def resume_run(run_id: str, request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as error:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from error
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    answers = body.get("answers", {})
    if not isinstance(answers, dict):
        raise HTTPException(status_code=400, detail="Answers must be an object")
    state = _load_run_state(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if state.awaiting_input is None:
        return JSONResponse(content=_run_response(state))
    action = answers.get("action")
    if state.awaiting_input == "clarification" and action:
        raise HTTPException(
            status_code=409,
            detail="Clarification answers are required before approving a search plan.",
        )
    if state.awaiting_input == "approval" and action not in {"approve", "edit", "reject"}:
        raise HTTPException(
            status_code=400,
            detail="A search-plan action is required: approve, edit, or reject.",
        )
    if state.awaiting_input == "approval" and action == "edit":
        if state.search_plan is None:
            raise HTTPException(status_code=409, detail="No search plan is available to edit.")
        try:
            validate_search_plan_edits(state.search_plan, answers.get("plan"))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    try:
        state = await run_in_threadpool(_graph().resume, run_id, answers)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run checkpoint not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        _logger.exception("Could not resume LangGraph run %s", run_id)
        raise HTTPException(
            status_code=500,
            detail=f"LangGraph could not resume this run ({type(error).__name__}).",
        ) from error

    return JSONResponse(content=_run_response(state))


@app.get("/api/runs/{run_id}/report.json", include_in_schema=True)
async def get_report_json(run_id: str) -> JSONResponse:
    state = _load_run_state(run_id)
    if state is None or not state.final_brief:
        raise HTTPException(status_code=404, detail="Report not available")
    return JSONResponse(content=state.final_brief, media_type="application/json")


@app.get("/api/runs/{run_id}/report.md", include_in_schema=True)
async def get_report_md(run_id: str) -> JSONResponse:
    state = _load_run_state(run_id)
    if state is None or not state.final_brief_markdown:
        raise HTTPException(status_code=404, detail="Report not available")
    return JSONResponse(
        content={"markdown": state.final_brief_markdown},
        media_type="text/markdown",
    )


@app.get("/api/runs/{run_id}/events", include_in_schema=True)
async def get_run_events(run_id: str) -> JSONResponse:
    state = _load_run_state(run_id)
    if state is None:
        return JSONResponse(content={"final": False, "events": []})
    events = [{"step": "LangGraph", "status": note} for note in state.run_notes]
    events.extend({"step": "Warning", "status": warning} for warning in state.warnings)
    events.extend({"step": "Error", "status": error} for error in state.errors)
    return JSONResponse(
        content={
            "final": state.run_status in {
                SearchStatus.COMPLETED,
                SearchStatus.FAILED,
                SearchStatus.REJECTED,
            },
            "events": events,
        }
    )


@app.get("/dashboard", include_in_schema=False)
async def dashboard_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request, "demo_mode": get_settings().enable_demo_mode},
    )


@app.get("/clarify", include_in_schema=False)
async def clarification_page(request: Request, run_id: str = "") -> HTMLResponse:
    state = _load_run_state(run_id) if run_id else None
    if state is None or state.awaiting_input != "clarification":
        raise HTTPException(status_code=404, detail="Clarification questions not found")
    return templates.TemplateResponse(
        request,
        "clarify.html",
        {
            "request": request,
            "app_name": "TalentScout AI",
            "run_id": run_id,
            "clarification_questions": state.clarification_questions,
            "questionnaire_warning": state.clarification_warning,
        },
    )


@app.get("/results", include_in_schema=False)
async def results_page(request: Request, run_id: str) -> HTMLResponse:
    if _load_run_state(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return templates.TemplateResponse(
        request,
        "results.html",
        {"request": request, "app_name": "TalentScout AI", "run_id": run_id},
    )


@app.get("/search-plan", include_in_schema=False)
async def search_plan_page(request: Request, run_id: str = "") -> HTMLResponse:
    state = _load_run_state(run_id) if run_id else None
    if state is None or state.awaiting_input != "approval":
        raise HTTPException(status_code=404, detail="Search plan not found")
    return templates.TemplateResponse(
        request,
        "search_plan.html",
        {
            "request": request,
            "app_name": "TalentScout AI",
            "run_id": run_id,
            "demo_mode": get_settings().enable_demo_mode,
        },
    )


@app.get("/api/examples/{scenario}", include_in_schema=True)
async def get_example_scenario(scenario: str) -> JSONResponse:
    examples = {
        "data_analyst_bangalore": {
            "request": "Data Analyst, Bangalore",
            "description": "Data analyst role in Bangalore, India",
        },
        "engineer_texas": {
            "request": "Engineer, Texas",
            "description": "Engineer role in Texas (requires clarification)",
        },
        "backend_developer_london": {
            "request": "Backend Developer, London",
            "description": "Backend developer role in London, UK",
        },
    }
    key = scenario.replace("-", "_")
    if key in examples:
        return JSONResponse(content=examples[key])
    return JSONResponse(
        content={
            "request": "Software Engineer, Berlin",
            "description": "Software Engineer role in Berlin",
        }
    )


@app.exception_handler(404)
async def not_found_handler(request: Request, exc: Any) -> JSONResponse:
    return JSONResponse(
        content={"error": "Not found", "detail": str(exc.detail)},
        status_code=404,
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Any) -> JSONResponse:
    return JSONResponse(
        content={"error": "Internal server error", "detail": str(exc)},
        status_code=500,
    )


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.app_host, port=settings.app_port)
