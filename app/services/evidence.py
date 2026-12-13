"""Evidence and confidence engine for TalentScout AI.

Every market insight must be traceable to actual retrieved postings.
Creates stable evidence references and calculates confidence using
documented rules rather than LLM self-confidence.
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class EvidenceRecord:
    """Stable evidence reference for a market insight."""

    posting_id: str = ""
    title: str = ""
    employer: str = ""
    source_url: str = ""
    retrieval_timestamp: str = ""
    skill: Optional[str] = None
    insight_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for JSON serialization."""
        return {
            k: v
            for k, v in asdict(self).items()
            if v is not None and v != ""
        }


def compute_confidence(
    relevant_count: int,
    salary_records: int,
    skill_posting_count: int,
    employer_count: int,
    evidence_level: str | None = None,
) -> Dict[str, str]:
    """Compute confidence levels using documented rules (not LLM self-confidence).

    Uses configurable thresholds:

    High:
    - At least 50 relevant supporting observations
    - Strong data completeness
    - Consistent evidence

    Medium:
    - At least 15 relevant supporting observations
    - Partial coverage or moderate uncertainty

    Low:
    - Fewer than 15 supporting observations
    - Missing fields, weak coverage or inconsistent evidence

    For salary: use comparable salary records rather than total retrieved postings.
    For skills: use successfully analyzed posting counts and supporting observations.

    These thresholds are engineering heuristics, not statistically calibrated
    confidence intervals. Explain this distinction clearly.

    Args:
        relevant_count: Number of unique relevant postings.
        salary_records: Number of valid comparable salary records.
        skill_posting_count: Number of postings successfully analyzed for skills.
        employer_count: Number of distinct employers.
        evidence_level: Optional explicit evidence level override.

    Returns:
        Dict mapping insight category to confidence level ("high"/"medium"/"low").
    """
    # If explicit evidence level provided, validate and use it
    if evidence_level:
        if evidence_level in ("high", "medium", "low"):
            return {"overall": evidence_level}

    # Default confidence computation based on metrics

    # Overall confidence
    if relevant_count >= 50 and salary_records >= 10 and skill_posting_count >= 10 and employer_count >= 5:
        overall = "high"
    elif relevant_count >= 15 and (salary_records >= 3 or skill_posting_count >= 3) and employer_count >= 2:
        overall = "medium"
    else:
        overall = "low"

    # Salary confidence: based on comparable salary records
    if salary_records >= 20:
        salary_conf = "high"
    elif salary_records >= 5:
        salary_conf = "medium"
    else:
        salary_conf = "low"

    # Skills confidence: based on successfully analyzed postings
    if skill_posting_count >= 30:
        skills_conf = "high"
    elif skill_posting_count >= 10:
        skills_conf = "medium"
    else:
        skills_conf = "low"

    # Demand confidence: based on employer concentration
    if employer_count >= 10:
        demand_conf = "high"
    elif employer_count >= 3:
        demand_conf = "medium"
    else:
        demand_conf = "low"

    return {
        "overall": overall,
        "salary": salary_conf,
        "skills": skills_conf,
        "demand": demand_conf,
    }


def make_evidence_reference(
    posting: Dict[str, Any],
    skill: str | None = None,
    insight_id: str | None = None,
) -> EvidenceRecord:
    """Create an evidence reference from a normalized posting dict.

    Args:
        posting: Normalized job posting dict.
        skill: Optional skill this evidence supports.
        insight_id: Optional identifier of the insight this evidence supports.

    Returns:
        EvidenceRecord with stable references.
    """
    return EvidenceRecord(
        posting_id=posting.get("provider_job_id", "") or posting.get("canonical_url", ""),
        title=posting.get("title", ""),
        employer=posting.get("employer", ""),
        source_url=posting.get("source_url", ""),
        retrieval_timestamp=posting.get("retrieval_timestamp", ""),
        skill=skill,
        insight_id=insight_id,
    )