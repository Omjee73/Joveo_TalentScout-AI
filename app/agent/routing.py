"""Conditional edge decisions for the live LangGraph workflow."""

from app.agent.state import GraphState, SearchStatus


def route_after_clarity(state: GraphState) -> str:
    if state.run_status == SearchStatus.FAILED:
        return "end"
    if state.awaiting_input == "clarification":
        return "clarify"
    return "plan"


def route_after_approval(state: GraphState) -> str:
    if state.approval_status == "approved":
        return "fetch"
    if (
        state.approval_status == "rejected"
        or state.run_status == SearchStatus.FAILED
    ):
        return "end"
    return "approval"


def route_after_fetch(state: GraphState) -> str:
    return "end" if state.run_status == SearchStatus.FAILED else "deduplicate"
