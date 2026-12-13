"""Routing logic for TalentScout AI LangGraph.

Implements the conditional edges as specified in the assessment:
- AssessClarity -> Clarify (ambiguous) or Plan (clear)
- CheckCoverage -> Broaden (insufficient) or Analyze (enough)
- Broaden -> Fetch (after retry limit not reached)
- Graph structure: START -> Intake -> AssessClarity -> (Clarify|Plan) -> Approval -> Fetch -> Deduplicate -> CheckCoverage -> (Broaden|Analyze) -> Aggregate -> GenerateBrief -> ValidateBrief -> END
"""

from __future__ import annotations

from typing import Sequence, TypedDict

from app.agent.state import GraphState, ClarificationStatus, SearchStatus, HiringOutlook
from app.config import get_settings


# ---------------------------------------------------------------------------
# Edge decision functions
# ---------------------------------------------------------------------------


def assess_clarity_router(state: GraphState) -> str:
    """Route from AssessClarity node based on request clarity.

    Returns:
        "clarify" if the request is ambiguous and clarification is needed.
        "plan" if the request is clear enough to proceed to search planning.
    """
    request = state.hiring_request

    # Check for minimum required information
    # A "clear" request has at least a role and location specified
    title_given = bool(request.title.strip())
    location_given = bool(request.location.strip())

    if not title_given or not location_given:
        return "clarify"

    # Additional checks: if country is missing but location is a known city/region,
    # we may still need clarification
    if not request.country.strip() and title_given and location_given:
        # Could ask for country, but proceed with search and let broadening handle it
        # for now, treat as clear enough to plan
        pass

    return "plan"


def assess_clarity_with_clarification_router(
    state: GraphState,
) -> str:
    """Router that considers clarification round count.

    Returns:
        "clarify" if we still have rounds remaining and request is ambiguous.
        "plan" if clarification rounds exhausted or request is clear.
    """
    max_rounds = get_settings().max_clarification_rounds

    if state.clarification_round_count >= max_rounds:
        return "plan"

    # If still within round limit and request unclear, continue clarifying
    return assess_clarity_router(state)


def check_coverage_router(state: GraphState) -> str:
    """Route from CheckCoverage node based on relevant posting count.

    Returns:
        "broaden" if unique relevant postings below minimum threshold and retries remain.
        "analyze" if enough postings collected or retries exhausted.
    """
    settings = get_settings()
    min_relevant = settings.min_relevant_postings
    max_retries = settings.max_search_retries

    relevant_count = len(state.unique_relevant_postings)
    retry_count = state.retry_count

    # If we've already retried the maximum, proceed with available evidence
    if retry_count >= max_retries:
        return "analyze"

    if relevant_count < min_relevant:
        return "broaden"

    return "analyze"


def broaden_router(state: GraphState) -> str:
    """Route after a broadening decision.

    Returns:
        "fetch" to execute a broadened search, or continue analysis if no more broadening possible.
    """
    retry_count = state.retry_count
    max_retries = get_settings().max_search_retries

    if retry_count < max_retries:
        return "fetch"

    # No more retries available, proceed with analysis
    return "analyze"


def should_continue_briefing(state: GraphState) -> str:
    """Final validation edge for the briefing step.

    Returns:
        "validate" to go to ValidateBrief node, or "END" if brief is complete.
    """
    # If there are critical errors, skip validation and end with error brief
    if state.errors and len(state.errors) >= 3:
        return "END"

    # If we have a brief with meaningful content, validate it
    if state.final_brief and state.final_brief.get("insights"):
        return "validate"

    return "END"


# ---------------------------------------------------------------------------
# State transition helpers
# ---------------------------------------------------------------------------

def increment_search_attempts(state: GraphState) -> GraphState:
    """Increment the search attempts counter and return updated state."""
    state.search_attempts += 1
    return state


def increment_retry_count(state: GraphState) -> GraphState:
    """Increment the broadening retry counter and return updated state."""
    state.retry_count += 1
    # Record the broadening decision in notes
    note = f"Search broadening retry #{state.retry_count} (relevant postings: {len(state.unique_relevant_postings)})"
    state.run_notes.append(note)
    return state


def set_approval_status(state: GraphState, status: str) -> GraphState:
    """Set the approval status and return updated state."""
    state.approval_status = status
    return state


def set_run_status(state: GraphState, status: SearchStatus) -> GraphState:
    """Set the run status and return updated state."""
    state.run_status = status
    return state


def add_error(state: GraphState, error: str) -> GraphState:
    """Add an error to the errors list and return updated state."""
    state.errors.append(error)
    return state


def add_warning(state: GraphState, warning: str) -> GraphState:
    """Add a warning to the warnings list and return updated state."""
    state.warnings.append(warning)
    return state


def clear_tooling_state(state: GraphState) -> GraphState:
    """Reset tooling-related fields for a fresh run."""
    state.tool_calls = []
    state.search_queries_generated = []
    return state