"""Typed state shared by the LangGraph hiring-market workflow."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ClarificationStatus(str, Enum):
    NONE = "none"
    ASKING = "asking"
    ANSWERED = "answered"
    EXHAUSTED = "exhausted"


class SearchStatus(str, Enum):
    IDLE = "idle"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    PLANNING = "planning"
    APPROVAL = "approval"
    FETCHING = "fetching"
    DEDUPLICATING = "deduplicating"
    CHECKCOVERAGE = "check_coverage"
    ANALYZING = "analyzing"
    AGGREGATING = "aggregating"
    BRIEFING = "briefing"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class HiringOutlook(str, Enum):
    FAVOURABLE = "favourable"
    COMPETITIVE = "competitive"
    HARD_TO_FILL = "hard to fill"
    INSUFFICIENT_DATA = "insufficient_data"


class EvidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class HiringRequest(BaseModel):
    raw_text: str = ""
    title: str = ""
    location: str = ""
    country: str = ""
    seniority: str = ""
    work_arrangement: str = ""
    currency: str = ""
    notes: str = ""


class SearchPlan(BaseModel):
    primary_title: str
    title_variants: list[str] = Field(default_factory=list)
    geographic_constraints: str
    country_code: str = ""
    seniority: str = ""
    work_arrangement: str = ""
    currency: str = ""
    date_range: str = "recent"
    target_posting_count: int = Field(default=100, gt=0)
    search_queries: list[str] = Field(default_factory=list)
    reason_for_queries: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    approved: bool = False
    edited: bool = False


class GraphState(BaseModel):
    """Serializable state checkpointed between API calls."""

    model_config = {
        "arbitrary_types_allowed": True,
        "validate_assignment": True,
        "extra": "allow",
    }

    run_id: str = ""
    thread_id: str = ""
    original_request: str = ""
    hiring_request: HiringRequest = Field(default_factory=HiringRequest)
    role: str = ""
    location: str = ""
    country: str = ""
    seniority: str = ""
    work_arrangement: str = ""
    currency: str = ""

    run_status: SearchStatus = SearchStatus.IDLE
    clarification_status: ClarificationStatus = ClarificationStatus.NONE
    clarification_round_count: int = 0
    clarification_questions: list[dict[str, Any]] = Field(default_factory=list)
    clarification_history: list[dict[str, Any]] = Field(default_factory=list)
    clarification_warning: str | None = None
    clarification_answers: dict[str, str] = Field(default_factory=dict)
    awaiting_input: str | None = None

    search_plan: SearchPlan | None = None
    approval_status: str = "pending"
    search_queries_generated: list[str] = Field(default_factory=list)
    broadening_decisions: list[str] = Field(default_factory=list)

    search_attempts: int = 0
    search_broadening_attempts: int = 0
    api_request_count: int = 0
    tool_call_count: int = 0
    tool_call_trace: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_postings: list[dict[str, Any]] = Field(default_factory=list)
    deduplicated_postings: list[dict[str, Any]] = Field(default_factory=list)
    unique_relevant_postings: list[dict[str, Any]] = Field(default_factory=list)
    batch_results: list[dict[str, Any]] = Field(default_factory=list)
    analysis_coverage: dict[str, int] = Field(default_factory=dict)
    aggregated_statistics: dict[str, Any] = Field(default_factory=dict)
    hiring_outlook: HiringOutlook = HiringOutlook.INSUFFICIENT_DATA
    aipipe_analysis: dict[str, Any] | None = None
    aipipe_warning: str | None = None

    assumptions: list[str] = Field(default_factory=list)
    final_brief: dict[str, Any] = Field(default_factory=dict)
    final_brief_markdown: str = ""
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)


def add_error(state: GraphState, error: str) -> GraphState:
    state.errors.append(error)
    return state


def add_warning(state: GraphState, warning: str) -> GraphState:
    state.warnings.append(warning)
    return state


def set_run_status(state: GraphState, status: SearchStatus) -> GraphState:
    state.run_status = status
    return state
