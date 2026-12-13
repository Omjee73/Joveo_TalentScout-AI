"""Stable posting fingerprints used by the LangGraph deduplication node."""

from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import urldefrag


def fingerprint_posting(posting: dict[str, Any]) -> str:
    """Prefer provider identity, then URL, then exact content evidence."""
    job_id = str(posting.get("provider_job_id") or "").strip().lower()
    if job_id:
        return f"id:{job_id}"

    url = (
        str(posting.get("canonical_url") or posting.get("source_url") or "")
        .strip()
        .lower()
    )
    if url:
        return f"url:{urldefrag(url)[0]}"

    fields = ("title", "employer", "location", "description", "last_updated_at")
    values = [
        " ".join(str(posting.get(field) or "").lower().split()) for field in fields
    ]
    if not all(values[:3]) or not values[3]:
        return ""
    digest = hashlib.sha256("\x1f".join(values).encode("utf-8")).hexdigest()
    return f"content:{digest}"
