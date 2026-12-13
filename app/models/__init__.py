"""Validated market-analysis and final-brief schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["high", "medium", "low"]
Outlook = Literal["favourable", "competitive", "hard to fill"]
ReportOutlook = Literal[
    "favourable", "competitive", "hard to fill", "insufficient_data"
]
InsightCategory = Literal["demand", "compensation", "skills"]


class MarketAnalysisFinding(BaseModel):
    """A model-generated finding tied to supplied posting identifiers."""

    finding: str = Field(min_length=1, max_length=400)
    evidence_ids: list[str] = Field(min_length=1, max_length=10)


class MarketBatchAnalysis(BaseModel):
    """Structured AIPipe analysis for one bounded posting batch."""

    market_summary: str = Field(min_length=1, max_length=700)
    demand_findings: list[MarketAnalysisFinding] = Field(
        default_factory=list, max_length=4
    )
    compensation_findings: list[MarketAnalysisFinding] = Field(
        default_factory=list, max_length=4
    )
    skills_findings: list[MarketAnalysisFinding] = Field(
        default_factory=list, max_length=4
    )
    hiring_outlook: Outlook | None = None
    outlook_reason: str = Field(default="", max_length=400)
    outlook_evidence_ids: list[str] = Field(default_factory=list, max_length=10)


class MarketInsight(BaseModel):
    """Evidence-linked report finding with heuristic confidence."""

    id: str
    category: InsightCategory
    finding: str
    confidence: Confidence
    evidence_count: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class SkillMetric(BaseModel):
    """Skill frequency with an explicit posting denominator and evidence."""

    skill: str
    posting_count: int = Field(ge=0)
    percentage: float = Field(ge=0, le=100)
    denominator: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class EmployerMetric(BaseModel):
    employer: str
    posting_count: int = Field(ge=0)


class MarketBrief(BaseModel):
    """Validated JSON contract shared by API and Markdown rendering."""

    market_summary: str
    insights: list[MarketInsight] = Field(default_factory=list)
    suggested_job_title: str
    recommended_salary_band: str
    top_skills: list[str] = Field(default_factory=list)
    skill_metrics: list[SkillMetric] = Field(default_factory=list)
    hiring_outlook: ReportOutlook
    outlook_explanation: str
    questions_answers: dict[str, list[str]] = Field(default_factory=dict)
    search_attempts: int = Field(ge=0)
    search_broadening_attempts: int = Field(ge=0)
    broadening_decisions: list[str] = Field(default_factory=list)
    tool_call_count: int = Field(ge=0)
    api_request_count: int = Field(ge=0)
    postings_analyzed: int = Field(ge=0)
    postings_retrieved: int = Field(ge=0)
    postings_unique: int = Field(ge=0)
    postings_with_verified_location: int = Field(ge=0)
    distinct_employers: int = Field(ge=0)
    top_hiring_employers: list[EmployerMetric] = Field(default_factory=list)
    recently_updated_30d: int = Field(ge=0)
    median_salary: float | None = Field(default=None, ge=0)
    p25_salary: float | None = Field(default=None, ge=0)
    p75_salary: float | None = Field(default=None, ge=0)
    middle_50_range: tuple[float, float] | None = None
    salary_currency: str | None = None
    salary_period: Literal["annual"] | None = None
    salary_disclosure_rate: float = Field(ge=0, le=100)
    comparable_salary_observation_count: int = Field(ge=0)
    salary_annualization_assumptions: list[str] = Field(default_factory=list)
    analysis_coverage: dict[str, int] = Field(default_factory=dict)
    search_queries: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)
    tool_call_trace: list[dict[str, object]] = Field(default_factory=list)
    assumptions_and_limitations: str
    source_references: list[dict[str, str]] = Field(default_factory=list)
    sample_postings: list[dict[str, object]] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_retrieval_timestamp: str
