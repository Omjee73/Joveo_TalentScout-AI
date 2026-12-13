"""Conditional edge decisions for the live LangGraph workflow."""

from app.agent.state import GraphState, SearchStatus
from app.config import get_settings


def route_after_clarity(state: GraphState) -> str:
    if state.run_status == SearchStatus.FAILED:
        return "end"
    if state.awaiting_input == "clarification":
        return "clarify"
    return "plan"


def route_after_approval(state: GraphState) -> str:
    if state.approval_status == "approved":
        return "fetch"
    if state.approval_status == "rejected" or state.run_status == SearchStatus.FAILED:
        return "end"
    return "approval"


def route_after_fetch(state: GraphState) -> str:
    return "end" if state.run_status == SearchStatus.FAILED else "deduplicate"


def route_after_coverage(state: GraphState) -> str:
    settings = get_settings()
    plan = state.search_plan
    has_variant = plan is not None and state.search_broadening_attempts + 1 < len(
        plan.title_variants
    )
    can_retry = (
        len(state.unique_relevant_postings) < settings.min_relevant_postings
        and state.search_broadening_attempts < settings.max_search_retries
        and state.tool_call_count < settings.max_tool_calls
        and len(state.retrieved_postings) < settings.max_postings
        and has_variant
    )
    return "broaden" if can_retry else "analyze"
