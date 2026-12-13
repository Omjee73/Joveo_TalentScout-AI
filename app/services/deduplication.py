"""Deterministic deduplication service for TalentScout AI.

Provides fingerprint-based deduplication and relevance filtering.
All operations are deterministic Python - no LLM dependency.
"""

from __future__ import annotations

from typing import List, Dict, Any, Set, Tuple
import re


def fingerprint_posting(posting: Dict[str, Any]) -> str:
    """Create a deterministic fingerprint for a job posting.

    Uses three strategies in priority order:
    1. Provider job ID (most reliable)
    2. Canonical source URL
    3. Normalized employer + title + location fingerprint

    Args:
        posting: Dict with posting data.

    Returns:
        Lowercase canonical fingerprint string.
    """
    # Strategy 1: Provider job ID
    job_id = posting.get("provider_job_id", "").strip().lower()
    if job_id:
        return job_id

    # Strategy 2: Canonical source URL
    url = posting.get("canonical_url", "").strip().lower()
    if url:
        return url

    # Strategy 3: Normalized employer + title + location fingerprint
    employer = (
        posting.get("employer", "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace(".", "")
    )
    title = (
        posting.get("title", "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace(".", "")
    )
    location = (
        posting.get("location", "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace(".", "")
    )

    components = [employer, title, location]
    components = [c for c in components if c]  # Remove empties
    if not components:
        return ""

    components.sort()
    return "|".join(components)


def deduplicate_postings(
    postings: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deduplicate postings and return unique relevant ones.

    Args:
        postings: List of raw posting dicts.

    Returns:
        (unique_postings, duplicate_count, raw_count)
    """
    if not postings:
        return [], 0, 0

    seen_fingerprints: Set[str] = set()
    unique: List[Dict[str, Any]] = []
    duplicate_count = 0

    for posting in postings:
        fp = fingerprint_posting(posting)
        if fp in seen_fingerprints:
            duplicate_count += 1
            continue
        seen_fingerprints.add(fp)
        unique.append(posting)

    # Apply relevance filtering
    from app.services.deduplication import _filter_by_relevance as _rel

    unique_relevant = _rel(unique)

    irrelevant_count = len(unique) - len(unique_relevant)

    return unique_relevant, duplicate_count, irrelevant_count


def _filter_by_relevance(
    postings: List[Dict[str, Any]],
    hiring_request: Any = None,
) -> List[Dict[str, Any]]:
    """Filter postings by relevance to the requested role, location, and seniority."""

    # Try to get hiring request from state
    from app.config import get_settings
    from app.agent.state import HiringRequest

    if hiring_request is None:
        # Try to get from settings defaults
        settings_val = get_settings()
        hiring_request = HiringRequest(
            title=settings_val.get("default_role", ""),
            location=settings_val.get("default_location", ""),
            country=settings_val.get("default_country", ""),
            seniority=settings_val.get("default_seniority", ""),
        )

    # Use the state's hiring request if available and has the right attributes
    if hasattr(hiring_request, 'title') and hasattr(hiring_request, 'location'):
        role_kw = [k.lower() for k in [hiring_request.title] if k.strip()]
        location_lc = hiring_request.location.lower()
        seniority_lc = (hiring_request.seniority or "").lower()
    else:
        role_kw, location_lc, seniority_lc = [], "", ""

    relevant: List[Dict[str, Any]] = []

    for posting in postings:
        title = posting.get("title", "").lower()
        posting_location = posting.get("location", "").lower()
        posting_seniority = posting.get("seniority", "").lower()

        # Role relevance
        role_match = any(kw in title for kw in role_kw) if role_kw else True

        # Location relevance
        location_match = location_lc in posting_location if location_lc else True

        # Seniority relevance
        seniority_match = (
            seniority_lc in posting_seniority
            if seniority_lc
            and seniority_lc not in {"junior", "mid", "senior", "lead"}
            else True
        )

        if role_match and location_match:
            if not seniority_lc or seniority_match:
                relevant.append(posting)

    # If no specific relevance filters and we have postings, return first half
    if not role_kw and not location_lc and not seniority_lc and relevant:
        relevant = postings[: max(1, len(postings) // 2)]

    return relevant