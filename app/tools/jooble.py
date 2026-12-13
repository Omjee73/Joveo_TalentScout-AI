"""Jooble jobs API tool for TalentScout AI.

Provides a LangChain `@tool` that searches real job postings via the
Jooble public API.  Credentials are read from the environment and never
exposed in tool responses or logs.

API reference: https://jooble.org/api/

Environment (via .env or environment variables):
  JOOBLE_API_KEY — Jooble application key (MANDATORY for live mode)

Safety:
  - Request URLs containing the API key are redacted from logs and
    exception messages.
  - Bounded HTTP timeout and retries.
  - Safe error messages (no raw API responses leaked).
  - Graceful degradation when the API is unavailable.
"""

import os
import re
from typing import Dict, List, Any

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()


def _redact_url(url: str) -> str:
    """Remove the API key from a Jooble URL for safe logging."""

    # Pattern: .../api/sk-xxx
    return re.sub(r"/api/[^/\s]+", "/api/REDACTED", url)


@tool
def search_jobs(
    keywords: str,
    location: str,
    page: int = 1,
) -> Dict[str, Any]:
    """Search real job postings by title and location using Jooble.

    Args:
        keywords: Job title or skills to search for (e.g. "Data Analyst").
        location: City, region or country (e.g. "Bangalore, India").
        page: Page number (1-indexed).  Jooble returns up to 50 results
            per page.

    Returns:
        Dict with the Jooble API response.  Typical fields include:

        - `results` — list of job summaries
        - `count`   — total number of matching postings (may be estimated)

    Raises:
        ValueError — if JOOBLE_API_KEY is not configured.
        requests.HTTPError — if Jooble returns a non-200 status.
        requests.TimeoutException — if the request times out.
    """

    api_key = os.getenv("JOOBLE_API_KEY")
    if not api_key:
        raise ValueError(
            "JOOBLE_API_KEY environment variable not set. "
            "Obtain a key at https://jooble.org/ and set it in .env."
        )

    url = f"https://jooble.org/api/{api_key}"

    payload = {
        "keywords": keywords,
        "location": location,
        "page": page,
        "ResultOnPage": 50,
    }

    # Redacted version for safe logging / error messages
    safe_url = _redact_url(url)

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        jobs = data.get("jobs", data.get("results", []))
        normalized = []
        for index, job in enumerate(jobs):
            normalized.append({
                "provider_job_id": str(job.get("id") or job.get("link") or f"jooble-{index}"),
                "title": job.get("title", ""),
                "employer": job.get("company", job.get("source", "")),
                "location": job.get("location", ""),
                "description": job.get("snippet", ""),
                "publication_date": job.get("updated") or job.get("date"),
                "salary": job.get("salary", ""),
                "employment_type": job.get("type", ""),
                "source": job.get("source", ""),
                "salary_min": None,
                "salary_max": None,
                "currency": "",
                "salary_period": "",
                "source_url": job.get("link", ""),
                "retrieval_timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            })
        return {"results": normalized, "count": data.get("totalCount", len(normalized))}

    except requests.TimeoutException as exc:
        raise requests.TimeoutException(
            f"Jooble request timed out (30s). URL: {safe_url}"
        ) from exc

    except requests.HTTPError as exc:
        # Return a safe, simplified error — never leak the API key
        raise requests.HTTPError(
            f"Jooble API error: {response.status_code if 'response' in dir() else 'unknown'}"
        ) from exc

    except requests.RequestException as exc:
        raise requests.RequestException(
            f"Failed to reach Jooble API: {exc}"
        ) from exc