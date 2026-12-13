"""Pydantic models for TalentScout AI structured output."""

from __future__ import annotations

from typing import (
    Dict,
    List,
    Optional,
    Any,
)

from pydantic import BaseModel, Field, Json

from enum import Enum


class ConfidenceLevel(str, Enum):
    """Confidence level for evidence and insights."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# ---------------------------------------------------------------------------
# Core market brief model
# ---------------------------------------------------------------------------


class MarketBrief(BaseModel):
    """The final structured market brief output."""

    model_config = {
        "use_enum_values": True,
    }

    market_summary: str = Field(
        description="Two-to-three sentence overview of the talent market."
    )
    insights: List[MarketInsight] = Field(
        default_factory=list,
        description="Evidence-backed market insights with confidence levels.",
    )
    suggested_job_title: str = Field(
        description="Recommended job title for the search."
    )
    recommended_salary_band: str = Field(
        description="Recommended salary band, or 'unavailable'."
    )
    top_skills: List[str] = Field(
        default_factory=list,
        description="Top canonical skill names ranked by frequency."
    )
    hiring_outlook: str = Field(
        description="One of: 'favourable', 'competitive', 'hard to fill'."
    )
    outlook_explanation: str = Field(
        description="One-line evidence-backed explanation."
    )
    questions_answers: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Map of 'questions' and 'answers'."
    )
    search_attempts: int = Field(
        default=0, description="Number of search/fetch attempts."
    )
    broadening_decisions: List[str] = Field(
        default_factory=list,
        description="Notes on broadening decisions."
    )
    postings_analyzed: int = Field(
        default=0, description="Number of relevant postings analyzed."
    )
    assumptions_and_limitations: str = Field(
        description="Combined assumptions and limitations narrative."
    )
    source_references: List[Any] = Field(
        default_factory=list,
        description="Stable references to source postings."
    )
    data_retrieval_timestamp: str = Field(
        description="ISO-8601 timestamp of data retrieval."
    )


# ---------------------------------------------------------------------------
# Market insight model
# ---------------------------------------------------------------------------


class MarketInsight(BaseModel):
    """A single evidence-backed market insight."""
    id: str = Field(description="Unique identifier for this insight.")
    text: str = Field(description="The insight statement.")
    confidence: str = Field(description="Confidence level: 'high', 'medium', 'low'.")
    evidence_count: int = Field(description="Number of supporting observations.")


# ---------------------------------------------------------------------------
# Compensation summary model
# ---------------------------------------------------------------------------


class CompensationSummary(BaseModel):
    """Summary of compensation data from the analysis."""
    median_salary: Optional[float] = Field(
        default=None, description="Median annual salary."
    )
    p25_salary: Optional[float] = Field(
        default=None, description="25th percentile annual salary."
    )
    p75_salary: Optional[float] = Field(
        default=None, description="75th percentile annual salary."
    )
    middle_50_range: Optional[tuple] = Field(
        default=None, description=" (p25, p75) salary range."
    )
    salary_disclosure_rate: float = Field(
        default=0.0, description="Percentage of salaries employer-disclosed (0-100)."
    )
    valid_records: int = Field(
        default=0, description="Number of valid salary records."
    )
    estimated_records: int = Field(
        default=0, description="Number of provider-estimated salary records."
    )
    employer_disclosed: int = Field(
        default=0, description="Number of employer-disclosed salary records."
    )


# ---------------------------------------------------------------------------
# Demand summary model
# ---------------------------------------------------------------------------


class DemandSummary(BaseModel):
    """Summary of demand-side signals."""
    unique_postings: int = Field(description="Number of unique relevant postings.")
    distinct_employers: int = Field(description="Number of distinct employers.")
    recent_postings_30d: int = Field(description="Postings from the last 30 days.")
    seniority_distribution: Dict[str, int] = Field(
        default_factory=dict, description="Distribution by seniority."
    )
    location_distribution: Dict[str, int] = Field(
        default_factory=dict, description="Distribution by location."
    )
    work_arrangement_distribution: Dict[str, int] = Field(
        default_factory=lambda: {"remote": 0, "hybrid": 0, "onsite": 0},
        description="Distribution by work arrangement type."
    )
    remote_ratio: float = Field(
        default=0.0, description="Percentage remote (0-100)."
    )
    hybrid_ratio: float = Field(
        default=0.0, description="Percentage hybrid (0-100)."
    )
    on_site_ratio: float = Field(
        default=0.0, description="Percentage onsite (0-100)."
    )


# ---------------------------------------------------------------------------
# Skill frequency model
# ---------------------------------------------------------------------------


class SkillFrequency(BaseModel):
    """Frequency of a canonical skill across analyzed postings."""
    skill_name: str = Field(description="Canonical skill name.")
    posting_count: int = Field(
        description="Number of postings mentioning this skill."
    )
    percentage: float = Field(
        description="Percentage of analyzed postings (0-100)."
    )
    evidence_posting_ids: List[str] = Field(
        default_factory=list,
        description="Posting IDs that support this skill."
    )
    confidence: str = Field(description="Confidence: 'high', 'medium', 'low'.")


# ---------------------------------------------------------------------------
# Recommendations model
# ---------------------------------------------------------------------------


class Recommendations(BaseModel):
    """Recommendations based on the market brief analysis."""
    salary_recommendation: str = Field(
        description="Recommended salary band or 'unavailable'."
    )
    skill_recommendations: List[str] = Field(
        default_factory=list, description="Skill gaps or priorities."
    )
    search_recommendations: List[str] = Field(
        default_factory=list, description="Suggested search plan adjustments."
    )
    outlook_recommendations: List[str] = Field(
        default_factory=list, description="Actions based on hiring outlook."
    )


# ---------------------------------------------------------------------------
# Hiring outlook model
# ---------------------------------------------------------------------------


class HiringOutlook(BaseModel):
    """Hiring outlook with exactly one of: favourable, competitive, hard to fill."""
    outlook: str = Field(description="One of: 'favourable', 'competitive', 'hard to fill'.")
    explanation: str = Field(description="One-line evidence-backed reason.")
    confidence: str = Field(description="Confidence: 'high', 'medium', 'low'.")


# ---------------------------------------------------------------------------
# Evidence record model
# ---------------------------------------------------------------------------


class EvidenceRecord(BaseModel):
    """Stable evidence reference for a market insight."""
    posting_id: str = Field(description="Provider job ID or canonical identifier.")
    title: str = Field(description="Job title associated with the evidence.")
    employer: str = Field(description="Employer associated with the evidence.")
    source_url: str = Field(description="URL linking to the original posting.")
    retrieval_timestamp: str = Field(
        description="ISO-8601 timestamp when the posting was retrieved."
    )
    skill: Optional[str] = Field(
        default=None, description="Skill this evidence supports (if applicable)."
    )
    insight_id: Optional[str] = Field(
        default=None, description="Identifier of the insight this evidence supports."
    )