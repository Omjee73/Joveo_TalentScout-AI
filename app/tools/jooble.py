"""Bounded, credential-safe Jooble search tool."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Annotated, Any

import requests
from langchain_core.tools import tool
from pydantic import Field


class JoobleAPIError(RuntimeError):
    """Sanitized Jooble failure; never includes request URLs or API keys."""

    def __init__(
        self,
        status_code: int | None,
        message: str,
        request_attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_attempts = request_attempts


def _redact_url(url: str) -> str:
    return re.sub(r"/api/[^/\s]+", "/api/REDACTED", url)


def _post_with_retries(
    url: str,
    payload: dict[str, Any],
    timeout: int,
    retries: int,
) -> tuple[Any, int]:
    safe_url = _redact_url(url)
    for attempt in range(retries + 1):
        try:
            response = requests.post(url, json=payload, timeout=timeout)
        except requests.Timeout as error:
            if attempt < retries:
                continue
            raise JoobleAPIError(
                None,
                f"Jooble request timed out after {timeout}s.",
                request_attempts=attempt + 1,
            ) from error
        except requests.RequestException as error:
            if attempt < retries:
                continue
            raise JoobleAPIError(
                None,
                "Could not connect to Jooble.",
                request_attempts=attempt + 1,
            ) from error

        if response.status_code == 429:
            raise JoobleAPIError(
                429,
                "Jooble returned HTTP 429; its daily request limit may be exhausted.",
                request_attempts=attempt + 1,
            )
        if response.status_code >= 500 and attempt < retries:
            continue
        if response.status_code < 200 or response.status_code >= 300:
            raise JoobleAPIError(
                response.status_code,
                f"Jooble returned HTTP {response.status_code} ({safe_url}).",
                request_attempts=attempt + 1,
            )
        return response, attempt + 1
    raise JoobleAPIError(None, "Jooble request did not produce a response.")


def _normalize_response(response: Any, request_attempts: int) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as error:
        raise JoobleAPIError(
            response.status_code,
            "Jooble returned invalid JSON.",
            request_attempts=request_attempts,
        ) from error
    if not isinstance(data, dict):
        raise JoobleAPIError(
            response.status_code,
            "Jooble returned an invalid response.",
            request_attempts=request_attempts,
        )

    jobs = data.get("jobs", [])
    if not isinstance(jobs, list):
        raise JoobleAPIError(
            response.status_code,
            "Jooble returned an invalid jobs list.",
            request_attempts=request_attempts,
        )

    retrieved_at = datetime.now(timezone.utc).isoformat()
    normalized = [
        {
            "provider_job_id": str(job.get("id") or ""),
            "title": str(job.get("title") or ""),
            "employer": str(job.get("company") or ""),
            "location": str(job.get("location") or ""),
            "description": str(job.get("snippet") or ""),
            "publication_date": None,
            "last_updated_at": str(job.get("updated") or ""),
            "salary": str(job.get("salary") or ""),
            "employment_type": str(job.get("type") or ""),
            "source": str(job.get("source") or ""),
            "source_url": str(job.get("link") or ""),
            "retrieval_timestamp": retrieved_at,
        }
        for job in jobs
        if isinstance(job, dict)
    ]
    return {
        "results": normalized,
        "count": data.get("totalCount", len(normalized)),
        "request_attempts": request_attempts,
    }


@tool
def search_jobs(
    keywords: str,
    location: str,
    page: Annotated[int, Field(ge=1)] = 1,
) -> dict[str, Any]:
    """Search Jooble for a role and location. Use only the approved plan values."""
    from app.config import get_settings

    settings = get_settings()
    api_key = settings.jooble_app_key
    if not api_key:
        raise ValueError("JOOBLE_API_KEY is not configured.")
    if not keywords.strip() or not location.strip():
        raise ValueError("Jooble search requires keywords and a location.")

    url = f"https://jooble.org/api/{api_key}"
    payload = {
        "keywords": keywords.strip(),
        "location": location.strip(),
        "page": page,
        "ResultOnPage": 50,
    }
    response, request_attempts = _post_with_retries(
        url,
        payload,
        settings.request_timeout_seconds,
        settings.max_transport_retries,
    )
    return _normalize_response(response, request_attempts)
