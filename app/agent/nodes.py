"""Executable nodes for the live LangGraph hiring-market workflow."""

from __future__ import annotations

import math
import re
from typing import Any

from langgraph.types import interrupt

from app.agent.state import (
    ClarificationStatus,
    GraphState,
    HiringRequest,
    SearchPlan,
    SearchStatus,
)
from app.config import get_settings
from app.services.market_report import (
    analyze_market_with_aipipe,
    build_market_report,
    matches_requested_location,
    matches_requested_role,
)
from app.services.deduplication import fingerprint_posting


def intake_node(state: GraphState) -> GraphState:
    """Parse user-supplied request fields without inventing missing details."""
    parts = [part.strip() for part in state.original_request.split(",")]
    title = parts[0] if parts else ""
    location = parts[1] if len(parts) > 1 else ""
    country = parts[2] if len(parts) > 2 else ""
    normalized = state.original_request.lower()

    seniority = next(
        (
            level
            for level in (
                "entry-level", "junior", "mid-level", "mid", "senior",
                "lead", "principal", "intern",
            )
            if re.search(rf"(?<![a-z]){re.escape(level)}(?![a-z])", normalized)
        ),
        "",
    )
    work_arrangement = next(
        (
            arrangement
            for arrangement in ("remote", "hybrid", "on-site", "onsite")
            if re.search(
                rf"(?<![a-z]){re.escape(arrangement)}(?![a-z])", normalized
            )
        ),
        "",
    )

    state.hiring_request = HiringRequest(
        raw_text=state.original_request,
        title=title,
        location=location,
        country=country,
        seniority=seniority,
        work_arrangement=work_arrangement,
    )
    state.role = title
    state.location = location
    state.country = country
    state.seniority = seniority
    state.work_arrangement = work_arrangement
    state.run_status = SearchStatus.IDLE
    state.run_notes.append("Request parsed.")
    return state


def assess_clarity_node(state: GraphState) -> GraphState:
    """Generate bounded, contextual questions only for missing request details."""
    from app.clarification import generate_questions

    settings = get_settings()
    request = state.hiring_request
    questions, warning = generate_questions(
        state.original_request,
        request.title,
        request.location,
        request.country,
        request.seniority,
        request.work_arrangement,
        use_ai=not settings.enable_demo_mode,
    )
    state.clarification_questions = questions
    state.clarification_warning = warning
    if warning and warning not in state.warnings:
        state.warnings.append(warning)
    state.clarification_history.extend(
        question for question in questions if question not in state.clarification_history
    )

    if questions and state.clarification_round_count < settings.max_clarification_rounds:
        state.clarification_status = ClarificationStatus.ASKING
        state.awaiting_input = "clarification"
        state.run_status = SearchStatus.AWAITING_CLARIFICATION
        return state

    if not request.title.strip() or not request.location.strip():
        state.errors.append(
            "A specific role and location are required before a search plan can be created."
        )
        state.clarification_status = ClarificationStatus.EXHAUSTED
        state.run_status = SearchStatus.FAILED
        return state

    if questions:
        state.clarification_status = ClarificationStatus.EXHAUSTED
        state.warnings.append(
            "Clarification limit reached; continuing with the available role and location."
        )
    else:
        state.clarification_status = (
            ClarificationStatus.ANSWERED
            if state.clarification_round_count
            else ClarificationStatus.NONE
        )
    state.clarification_questions = []
    state.awaiting_input = None
    state.run_status = SearchStatus.PLANNING
    return state


def clarify_node(state: GraphState) -> GraphState:
    """Pause the graph for questionnaire answers and merge them into its state."""
    state.awaiting_input = "clarification"
    response = interrupt(
        {
            "kind": "clarification",
            "questions": state.clarification_questions,
            "notice": state.clarification_warning,
        }
    )
    if not isinstance(response, dict):
        raise ValueError("Clarification answers must be a JSON object.")

    submitted = response.get("answers", response)
    if not isinstance(submitted, dict):
        raise ValueError("Clarification answers must be a JSON object.")

    for question in state.clarification_questions:
        field = question.get("field")
        if not field:
            continue
        value = submitted.get(field, submitted.get(question.get("id"), ""))
        if isinstance(value, str) and value.strip():
            state.clarification_answers[field] = value.strip()

    free_form = submitted.get("free_form", response.get("free_form", ""))
    if isinstance(free_form, str) and free_form.strip():
        state.hiring_request.notes = free_form.strip()
        state.clarification_answers["additional_context"] = free_form.strip()

    for field in ("role", "location", "country", "seniority", "work_arrangement"):
        answer = state.clarification_answers.get(field)
        if answer:
            setattr(state.hiring_request, "title" if field == "role" else field, answer)

    state.role = state.hiring_request.title
    state.location = state.hiring_request.location
    state.country = state.hiring_request.country
    state.seniority = state.hiring_request.seniority
    state.work_arrangement = state.hiring_request.work_arrangement
    state.clarification_round_count += 1
    state.clarification_status = ClarificationStatus.ANSWERED
    state.awaiting_input = None
    state.run_notes.append("Clarification answers received.")
    return state


def plan_node(state: GraphState) -> GraphState:
    """Create a deterministic, reviewable search plan from confirmed inputs."""
    settings = get_settings()
    request = state.hiring_request
    country_codes = {
        "india": "IN",
        "united states": "US",
        "usa": "US",
        "united kingdom": "GB",
        "uk": "GB",
        "germany": "DE",
        "canada": "CA",
        "australia": "AU",
    }
    country_code = country_codes.get(request.country.lower(), request.country.upper())
    location = ", ".join(
        part for part in (request.location, request.country) if part
    )
    assumptions = [f"Search for {request.title} roles in {location}."]
    if request.seniority:
        assumptions.append(f"Requested seniority: {request.seniority}.")
    if request.work_arrangement:
        assumptions.append(f"Requested work arrangement: {request.work_arrangement}.")
    if request.notes:
        assumptions.append(f"Additional user context: {request.notes}")

    state.search_plan = SearchPlan(
        primary_title=request.title,
        geographic_constraints=location,
        country_code=country_code,
        seniority=request.seniority,
        work_arrangement=request.work_arrangement,
        target_posting_count=settings.target_postings,
        search_queries=[request.title],
        reason_for_queries=[
            f"Search the requested role: {request.title}.",
            f"Keep the provider location constraint: {location}.",
        ],
        assumptions=assumptions,
    )
    state.search_queries_generated = [request.title]
    state.assumptions = assumptions
    state.approval_status = "pending"
    state.awaiting_input = "approval"
    state.run_status = SearchStatus.APPROVAL
    state.run_notes.append("Search plan created for human approval.")
    return state


def validate_search_plan_edits(
    search_plan: SearchPlan,
    edits: Any,
) -> SearchPlan:
    """Validate editable plan fields before a graph interrupt is resumed."""
    if not isinstance(edits, dict):
        raise ValueError("Edited search plan must be a JSON object.")
    if not edits:
        raise ValueError("Provide at least one search-plan field to edit.")

    allowed_fields = {
        "primary_title",
        "geographic_constraints",
        "country_code",
        "seniority",
        "work_arrangement",
        "target_posting_count",
    }
    unsupported_fields = set(edits) - allowed_fields
    if unsupported_fields:
        raise ValueError(
            "Unsupported search-plan fields: "
            + ", ".join(sorted(str(field) for field in unsupported_fields))
        )

    current = search_plan.model_dump()
    current.update(edits)
    current["search_queries"] = [str(current["primary_title"]).strip()]
    current["approved"] = False
    current["edited"] = True
    updated_plan = SearchPlan.model_validate(current)
    if not updated_plan.primary_title.strip():
        raise ValueError("The edited plan must include a role title.")
    if not updated_plan.geographic_constraints.strip():
        raise ValueError("The edited plan must include a location.")
    return updated_plan


def approval_node(state: GraphState) -> GraphState:
    """Pause for explicit plan approval; allow edits only through validated fields."""
    if state.search_plan is None:
        state.errors.append("Cannot request approval without a search plan.")
        state.run_status = SearchStatus.FAILED
        return state

    response = interrupt(
        {
            "kind": "approval",
            "search_plan": state.search_plan.model_dump(mode="json"),
        }
    )
    if not isinstance(response, dict):
        raise ValueError("Search-plan action must be a JSON object.")

    action = str(response.get("action", "")).strip().lower()
    if action == "approve":
        state.search_plan.approved = True
        state.approval_status = "approved"
        state.awaiting_input = None
        state.run_status = SearchStatus.FETCHING
        state.run_notes.append("Search plan approved.")
        return state
    if action == "reject":
        state.approval_status = "rejected"
        state.awaiting_input = None
        state.run_status = SearchStatus.REJECTED
        state.run_notes.append("Search plan rejected by user.")
        return state
    if action == "edit":
        edits = response.get("plan", {})
        if edits:
            state.search_plan = validate_search_plan_edits(state.search_plan, edits)
            state.hiring_request.title = state.search_plan.primary_title
            state.hiring_request.location = state.search_plan.geographic_constraints
            state.search_queries_generated = state.search_plan.search_queries
        state.awaiting_input = "approval"
        state.approval_status = "pending"
        state.run_status = SearchStatus.APPROVAL
        state.warnings.append(
            "Plan edit received. Review the updated plan and approve or reject it."
        )
        return state
    raise ValueError("Action must be one of: approve, edit, reject.")


def fetch_node(state: GraphState) -> GraphState:
    """Fetch bounded Jooble pages for the approved role and location."""
    settings = get_settings()
    plan = state.search_plan
    if plan is None:
        state.errors.append("Cannot fetch jobs without an approved search plan.")
        state.run_status = SearchStatus.FAILED
        return state
    if settings.enable_demo_mode:
        state.warnings.append(
            "Demo mode skips live Jooble search; no synthetic postings were added."
        )
        state.run_status = SearchStatus.DEDUPLICATING
        return state
    if not settings.jooble_app_key:
        state.errors.append("Jooble API key is not configured.")
        state.run_status = SearchStatus.FAILED
        return state

    from app.tools.jooble import search_jobs

    results: list[dict[str, Any]] = []
    pages_needed = max(1, math.ceil(plan.target_posting_count / 50))
    pages_needed = min(
        pages_needed,
        max(1, math.ceil(settings.max_postings / 50)),
        max(1, settings.max_tool_calls),
    )
    try:
        for page in range(1, pages_needed + 1):
            response = search_jobs.invoke(
                {
                    "keywords": plan.primary_title,
                    "location": plan.geographic_constraints,
                    "page": page,
                }
            )
            page_results = response.get("results", [])
            if not isinstance(page_results, list):
                raise ValueError("Jooble returned an invalid results payload.")
            results.extend(page_results)
            state.api_request_count += 1
            state.run_notes.append(
                f"Jooble page {page}: retrieved {len(page_results)} summaries."
            )
            if len(page_results) < 50:
                break
    except Exception as error:
        state.errors.append(f"Jooble search failed: {error}")
        state.run_status = SearchStatus.FAILED
        return state

    state.retrieved_postings.extend(results)
    state.retrieved_postings = state.retrieved_postings[: settings.max_postings]
    state.search_attempts += 1
    state.run_status = SearchStatus.DEDUPLICATING
    return state


def deduplicate_node(state: GraphState) -> GraphState:
    """Deduplicate provider results and keep only verified role/location evidence."""
    plan = state.search_plan
    if plan is None:
        state.errors.append("Cannot validate postings without a search plan.")
        state.run_status = SearchStatus.FAILED
        return state

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for posting in state.retrieved_postings:
        key = fingerprint_posting(posting)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(posting)

    state.retrieved_postings = unique
    state.unique_relevant_postings = [
        posting
        for posting in unique
        if matches_requested_location(posting, plan.geographic_constraints)
        and matches_requested_role(posting, plan.primary_title)
    ]
    excluded = len(unique) - len(state.unique_relevant_postings)
    state.run_notes.append(
        f"Evidence validation: {len(unique)} unique summaries, "
        f"{len(state.unique_relevant_postings)} verified, {excluded} excluded."
    )
    state.run_status = SearchStatus.CHECKCOVERAGE
    return state


def check_coverage_node(state: GraphState) -> GraphState:
    """Record evidence sufficiency; never broaden a search by relaxing location."""
    threshold = get_settings().min_relevant_postings
    count = len(state.unique_relevant_postings)
    state.run_notes.append(
        f"Coverage check: {count} verified postings; {threshold} required "
        "for directional market synthesis."
    )
    state.run_status = SearchStatus.ANALYZING
    return state


def analyze_node(state: GraphState) -> GraphState:
    """Use AIPipe only for a grounded narrative when the sample is adequate."""
    threshold = get_settings().min_relevant_postings
    postings = state.unique_relevant_postings
    if len(postings) < threshold:
        state.aipipe_analysis = None
        state.aipipe_warning = None
        state.run_notes.append("AIPipe market synthesis skipped: insufficient evidence.")
    else:
        plan = state.search_plan
        title = plan.primary_title if plan else state.role
        location = plan.geographic_constraints if plan else state.location
        state.aipipe_analysis, state.aipipe_warning = analyze_market_with_aipipe(
            postings, title, location
        )
        if state.aipipe_warning:
            state.warnings.append(state.aipipe_warning)
    state.run_status = SearchStatus.AGGREGATING
    return state


def aggregate_node(state: GraphState) -> GraphState:
    """Build deterministic metrics and preserve verified evidence in the report."""
    plan = state.search_plan
    if plan is None:
        state.errors.append("Cannot build a report without a search plan.")
        state.run_status = SearchStatus.FAILED
        return state

    brief = build_market_report(
        retrieved_postings=state.retrieved_postings,
        verified_postings=state.unique_relevant_postings,
        requested_title=plan.primary_title,
        requested_location=plan.geographic_constraints,
        plan=plan.model_dump(mode="python"),
        questions=state.clarification_history,
        answers=state.clarification_answers,
        minimum_sample_size=get_settings().min_relevant_postings,
        search_attempts=state.search_attempts,
        api_request_count=state.api_request_count,
        aipipe_analysis=state.aipipe_analysis,
        aipipe_warning=state.aipipe_warning,
    )
    state.final_brief = brief
    state.aggregated_statistics = {
        "postings_retrieved": brief["postings_retrieved"],
        "postings_analyzed": brief["postings_analyzed"],
        "distinct_employers": brief["distinct_employers"],
        "median_salary": brief["median_salary"],
        "salary_currency": brief["salary_currency"],
        "top_skills": brief["top_skills"],
        "hiring_outlook": brief["hiring_outlook"],
    }
    state.hiring_outlook = brief["hiring_outlook"]
    state.run_status = SearchStatus.BRIEFING
    return state


def generate_brief_node(state: GraphState) -> GraphState:
    """Render the already evidence-backed report as Markdown."""
    if not state.final_brief:
        state.errors.append("No market report was produced.")
        state.run_status = SearchStatus.FAILED
        return state
    state.final_brief_markdown = _brief_to_markdown(state.final_brief)
    state.run_status = SearchStatus.BRIEFING
    return state


def validate_brief_node(state: GraphState) -> GraphState:
    """Check core report invariants before exposing results to the API."""
    brief = state.final_brief
    required = {
        "market_summary",
        "postings_retrieved",
        "postings_analyzed",
        "top_skills",
        "hiring_outlook",
        "sample_postings",
    }
    missing = required.difference(brief)
    if missing:
        state.errors.append(
            "Market report is missing required fields: " + ", ".join(sorted(missing))
        )
        state.run_status = SearchStatus.FAILED
        return state
    if brief["postings_analyzed"] > brief["postings_retrieved"]:
        state.errors.append(
            "Report validation failed: verified postings exceed retrieved postings."
        )
        state.run_status = SearchStatus.FAILED
        return state
    state.run_notes.append("Final market report validated.")
    state.run_status = SearchStatus.COMPLETED
    return state


def _brief_to_markdown(brief: dict[str, Any]) -> str:
    lines = [
        "# TalentScout AI Market Brief",
        "",
        f"**Role:** {brief.get('suggested_job_title', 'N/A')}",
        "",
        brief.get("market_summary", ""),
        "",
        "## Metrics",
        "",
        f"- Postings retrieved: {brief.get('postings_retrieved', 0)}",
        f"- Role/location verified: {brief.get('postings_analyzed', 0)}",
        f"- Distinct employers: {brief.get('distinct_employers', 0)}",
        f"- Salary median: {brief.get('recommended_salary_band', 'Unavailable')}",
        f"- Hiring outlook: {brief.get('hiring_outlook', 'insufficient_data')}",
        "",
        "## Top skills",
        "",
    ]
    lines.extend(f"- {skill}" for skill in brief.get("top_skills", []))
    lines.extend(["", "## Data limitations", ""])
    lines.extend(f"- {note}" for note in brief.get("data_limitations", []))
    lines.extend(["", "## Evidence"])
    for posting in brief.get("sample_postings", []):
        title = posting.get("title") or "Untitled posting"
        link = posting.get("source_url")
        lines.append(f"- [{title}]({link})" if link else f"- {title}")
    return "\n".join(lines)
