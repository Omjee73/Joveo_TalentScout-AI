"""Deterministic demand analysis service for TalentScout AI.

Calculates demand-side signals from retrieved job postings:
- Unique posting counts
- Distinct employer counts
- Recent posting counts (30-day window)
- Distribution by location, seniority, and work arrangement
"""

from __future__ import annotations

from typing import Dict, List, Any, Set, Optional
from datetime import datetime, timedelta


def compute_demand_summary(
    postings: List[Dict[str, Any]],
    hiring_request: Any | None = None,
) -> Dict[str, Any]:
    """Compute deterministic demand-side analysis signals.

    Args:
        postings: List of unique relevant job postings.
        hiring_request: The original hiring request (for relevance context).

    Returns:
        Dict with demand summary statistics.
    """
    if not postings:
        return {
            "unique_postings": 0,
            "distinct_employers": 0,
            "recent_postings_30d": 0,
            "employer_distribution": {},
            "seniority_distribution": {},
            "location_distribution": {},
            "work_arrangement_distribution": {"remote": 0, "hybrid": 0, "onsite": 0},
            "remote_ratio": 0,
            "hybrid_ratio": 0,
            "on_site_ratio": 0,
        }

    # Distinct employers
    employers: Set[str] = set()
    recent_count = 0
    seniority_dist: Dict[str, int] = {}
    location_dist: Dict[str, int] = {}
    work_arrangement_dist: Dict[str, int] = {"remote": 0, "hybrid": 0, "onsite": 0}

    cutoff_date = datetime.utcnow() - timedelta(days=30)

    for posting in postings:
        # Employer
        employer = posting.get("employer", "")
        if employer:
            employers.add(employer)

        # Publication date recency
        pub_date = posting.get("publication_date")
        if pub_date:
            try:
                if isinstance(pub_date, str):
                    parsed = datetime.fromisoformat(
                        pub_date.replace("Z", "+00:00")
                    )
                    # Compare UTC times
                    now_utc = datetime.utcnow()
                    if (
                        now_utc
                        - parsed.replace(tzinfo=None)
                        <= timedelta(days=30)
                    ):
                        recent_count += 1
                elif isinstance(pub_date, datetime):
                    now_utc = datetime.utcnow()
                    if (
                        now_utc - pub_date.replace(tzinfo=None) <= timedelta(days=30)
                    ):
                        recent_count += 1
            except (ValueError, TypeError):
                pass

        # Seniority
        seniority = posting.get("seniority", "")
        if seniority:
            s_key = seniority.lower().strip()
            seniority_dist[s_key] = seniority_dist.get(s_key, 0) + 1

        # Location
        location = posting.get("location", "")
        if location:
            loc_key = location.lower().strip()
            location_dist[loc_key] = location_dist.get(loc_key, 0) + 1

        # Work arrangement
        wa = posting.get("work_arrangement", "")
        wa_lower = (wa or "").lower().strip()
        if wa_lower in work_arrangement_dist:
            work_arrangement_dist[wa_lower] += 1

    total = len(postings)
    remote = work_arrangement_dist.get("remote", 0)
    hybrid = work_arrangement_dist.get("hybrid", 0)
    onsite = work_arrangement_dist.get("onsite", 0)

    return {
        "unique_postings": total,
        "distinct_employers": len(employers),
        "recent_postings_30d": recent_count,
        "employer_distribution": _employer_distribution_summary(employers),
        "seniority_distribution": seniority_dist,
        "location_distribution": location_dist,
        "work_arrangement_distribution": work_arrangement_dist,
        "remote_ratio": round(remote / total * 100, 1) if total > 0 else 0,
        "hybrid_ratio": round(hybrid / total * 100, 1) if total > 0 else 0,
        "on_site_ratio": round(onsite / total * 100, 1) if total > 0 else 0,
    }


def _employer_distribution_summary(
    employers: Set[str],
    postings: List[Dict[str, Any]] | None = None,
) -> Dict[str, int]:
    """Compute employer distribution counts."""
    if postings is None:
        return {e: 0 for e in employers} if employers else {}

    # Count postings per employer
    dist: Dict[str, int] = {}
    for posting in postings:
        employer = posting.get("employer", "")
        if employer:
            dist[employer] = dist.get(employer, 0) + 1

    return dist