import pytest
import requests

from app.tools.jooble import JoobleAPIError, search_jobs


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


def _settings(retries=1):
    return type(
        "Settings",
        (),
        {
            "jooble_app_key": "test-secret-key",
            "max_transport_retries": retries,
            "request_timeout_seconds": 2,
        },
    )()


def test_jooble_retries_server_error_and_normalizes_updated_timestamp(monkeypatch):
    responses = [
        FakeResponse(503, {}),
        FakeResponse(
            200,
            {
                "totalCount": 1,
                "jobs": [
                    {
                        "id": "provider-123",
                        "title": "Data Analyst",
                        "company": "Example Co",
                        "location": "Bangalore, India",
                        "snippet": "Python and SQL",
                        "updated": "2025-01-02",
                        "salary": "$90,000 per year",
                        "link": "https://jobs.example/123",
                    }
                ],
            },
        ),
    ]
    calls = []

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return responses.pop(0)

    monkeypatch.setattr("app.config.get_settings", lambda: _settings())
    monkeypatch.setattr("app.tools.jooble.requests.post", post)

    result = search_jobs.invoke(
        {"keywords": "Data Analyst", "location": "Bangalore", "page": 1}
    )

    assert len(calls) == 2
    assert calls[-1][1]["ResultOnPage"] == 50
    posting = result["results"][0]
    assert posting["provider_job_id"] == "provider-123"
    assert posting["last_updated_at"] == "2025-01-02"
    assert posting["publication_date"] is None


def test_jooble_does_not_retry_rate_limit_or_leak_key(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append(url)
        return FakeResponse(429, {})

    monkeypatch.setattr("app.config.get_settings", lambda: _settings(retries=3))
    monkeypatch.setattr("app.tools.jooble.requests.post", post)

    with pytest.raises(JoobleAPIError) as error:
        search_jobs.invoke(
            {"keywords": "Data Analyst", "location": "Bangalore", "page": 1}
        )

    assert len(calls) == 1
    assert "429" in str(error.value)
    assert "test-secret-key" not in str(error.value)


def test_jooble_retries_timeout_only_within_configured_limit(monkeypatch):
    calls = 0

    def post(url, json, timeout):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise requests.Timeout()
        return FakeResponse(200, {"jobs": []})

    monkeypatch.setattr("app.config.get_settings", lambda: _settings(retries=2))
    monkeypatch.setattr("app.tools.jooble.requests.post", post)

    result = search_jobs.invoke(
        {"keywords": "Data Analyst", "location": "Bangalore", "page": 1}
    )

    assert calls == 3
    assert result["results"] == []
