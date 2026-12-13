"""Typed graph state for TalentScout AI LangGraph agent."""

from __future__ import annotations

from typing import (
    List,
    Optional,
    Dict,
    Any,
    Annotated,
)
from enum import Enum

from pydantic import BaseModel, Field


class ClarificationStatus(str, Enum):
    """Status of the clarification flow."""
    NONE = "none"
    ASKING = "asking"
    ANSWERED = "answered"
    EXHAUSTED = "exhausted"


class SearchStatus(str, Enum):
    """Status of the job search flow."""
    IDLE = "idle"
    FETCHING = "fetching"
    DEDUPLICATING = "deduplicating"
    ANALYZING = "analyzing"
    AGGREGATING = "aggregating"
    BRIEFING = "briefing"
    COMPLETED = "completed"
    FAILED = "failed"
    PLANNING = "planning"
    APPROVAL = "approval"
    CHECKCOVERAGE = "check_coverage"


class HiringOutlook(str, Enum):
    """Hiring outlook categories."""
    FAVOURABLE = "favourable"
    COMPETITIVE = "competitive"
    HARD_TO_FILL = "hard to fill"


class EvidenceLevel(str, Enum):
    """Confidence evidence levels."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class HiringRequest(BaseModel):
    """Original user hiring request."""
    raw_text: str = Field(default="", description="Unprocessed user input")
    title: str = Field(default="", description="Parsed job title")
    location: str = Field(default="", description="Parsed location/city")
    country: str = Field(default="", description="Parsed country")
    seniority: str = Field(default="", description="Parsed seniority level")
    work_arrangement: str = Field(
        default="", description="Remote, hybrid, onsite, etc."
    )
    notes: str = Field(default="", description="Any additional user-provided notes")


class SearchPlan(BaseModel):
    """Validated search plan."""
    primary_title: str = Field(description="Primary job title for search")
    title_variants: List[str] = Field(
        default_factory=list, description="Related title variants"
    )
    geographic_constraints: str = Field(
        description="City/region/state constraints"
    )
    country_code: str = Field(
        default="", description="ISO country code (e.g. 'US', 'IN')"
    )
    seniority: str = Field(default="", description="Seniority level filter")
    date_range: str = Field(
        default="recent", description="Date range for postings"
    )
    target_posting_count: int = Field(
        default=100, description="Target number of postings to retrieve"
    )
    search_queries: List[str] = Field(
        default_factory=list, description="Generated search query strings"
    )
    reason_for_queries: List[str] = Field(
        default_factory=list, description="Reason/justification for each query"
    )
    assumptions: List[str] = Field(
        default_factory=list, description="Explicit assumptions made during planning"
    )
    approved: bool = Field(default=False, description="Whether user has approved the plan")
    edited: bool = Field(
        default=False, description="Whether the plan was user-edited after generation"
    )


class ClarificationAnswers(BaseModel):
    """Answers provided by user during clarification."""
    discipline: str = Field(
        default="", description="Engineering discipline, role type, etc."
    )
    city_region: str = Field(
        default="", description="City or region specification"
    )
    seniority_level: str = Field(
        default="", description="Seniority level (e.g. junior, mid, senior, lead)"
    )
    work_arrangment: str = Field(
        default="",
        description="Remote, hybrid, or onsite preference",
    )
    free_form: str = Field(
        default="", description="Any other user-provided free-form answers"
    )


class RunMetrics(BaseModel):
    """Runtime metrics collected during a graph execution run."""
    start_time: float = Field(
        default=0.0, description="Wall-clock start time (epoch)"
    )
    end_time: float = Field(
        default=0.0, description="Wall-clock end time (epoch)"
    )
    llm_call_count: int = Field(
        default=0, description="Total number of LLM calls made"
    )
    tool_call_count: int = Field(
        default=0, description="Total number of tool calls made"
    )
    api_request_count: int = Field(
        default=0, description="Total Adzuna API requests"
    )
    postings_retrieved: int = Field(
        default=0, description="Total raw postings retrieved from API"
    )
    postings_duplicate: int = Field(
        default=0, description="Count of duplicate postings removed"
    )
    postings_irrelevant: int = Field(
        default=0, description="Postings excluded by relevance filtering"
    )
    postings_unique_relevant: int = Field(
        default=0, description="Final count of unique, relevant postings"
    )
    batch_count: int = Field(
        default=0, description="Number of batch analysis runs"
    )
    batch_successful: int = Field(
        default=0, description="Number of successfully completed batches"
    )
    batch_failed: int = Field(
        default=0, description="Number of failed batches (recovered or skipped)"
    )


class GraphState(BaseModel):
    """Typed state for the TalentScout AI LangGraph agent."""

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

    run_status: SearchStatus = SearchStatus.IDLE
    clarification_status: ClarificationStatus = ClarificationStatus.NONE
    clarification_questions: List[str] = Field(default_factory=list)
    clarification_answers: Optional[ClarificationAnswers] = None
    clarification_round_count: int = 0

    search_plan: Optional[SearchPlan] = None
    approval_status: str = "pending"
    search_queries_generated: List[str] = Field(default_factory=list)

    search_attempts: int = 0
    retry_count: int = 0
    api_request_count: int = 0
    retrieved_postings: List[Dict[str, Any]] = Field(default_factory=list)
    unique_relevant_postings: List[Dict[str, Any]] = Field(default_factory=list)

    batch_results: List[Dict[str, Any]] = Field(default_factory=list)
    aggregated_statistics: Dict[str, Any] = Field(default_factory=dict)
    confidence_assessments: Dict[str, Any] = Field(default_factory=dict)
    evidence_references: List[Dict[str, Any]] = Field(default_factory=list)
    hiring_outlook: HiringOutlook = HiringOutlook.COMPETITIVE

    final_brief: Dict[str, Any] = Field(default_factory=dict)
    final_brief_markdown: str = ""

    tool_calls: List[Any] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    run_notes: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper functions for state manipulation
# ---------------------------------------------------------------------------


def add_error(state: GraphState, error: str) -> GraphState:
    """Add an error to the errors list and return updated state."""
    state.errors.append(error)
    return state


def add_warning(state: GraphState, warning: str) -> GraphState:
    """Add a warning to the warnings list and return updated state."""
    state.warnings.append(warning)
    return state


def increment_search_attempts(state: GraphState) -> GraphState:
    """Increment the search attempts counter and return updated state."""
    state.search_attempts += 1
    return state


def increment_retry_count(state: GraphState) -> GraphState:
    """Increment the broadening retry counter and return updated state."""
    state.retry_count += 1
    note = f"Search broadening retry #{state.retry_count}"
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


def clear_tooling_state(state: GraphState) -> GraphState:
    """Reset tooling-related fields for a fresh run."""
    state.tool_calls = []
    state.search_queries_generated = []
    return state