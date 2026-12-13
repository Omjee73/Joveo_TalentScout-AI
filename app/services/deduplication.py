"""Stable posting fingerprints used by the LangGraph deduplication node."""

from __future__ import annotations

from typing import Any


def fingerprint_posting(posting: dict[str, Any]) -> str:
    """Create a stable fingerprint using provider ID, URL, or job details."""
    job_id = str(posting.get("provider_job_id") or "").strip().lower()
    if job_id:
        return job_id

    url = str(posting.get("canonical_url") or "").strip().lower()
    if url:
        return url

    components = [
        str(posting.get(field) or "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace(".", "")
        for field in ("employer", "title", "location")
    ]
    components = [component for component in components if component]
    return "|".join(sorted(components))
