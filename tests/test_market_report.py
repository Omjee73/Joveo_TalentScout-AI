import json
from datetime import date
from types import SimpleNamespace

from app.agent.nodes import (
    _run_model_directed_jooble_search,
    broaden_search_node,
    deduplicate_node,
)
from app.agent.state import GraphState, SearchPlan
from app.services.market_report import (
    analyze_market_with_aipipe,
    build_market_report,
)


def _postings(count):
    return [
        {
            "provider_job_id": f"job-{index}",
            "title": "Data Analyst",
            "employer": f"Employer {index // 50}",
            "location": "Bangalore, India",
            "description": "Python and SQL experience required.",
            "salary": "$90,000 - $110,000 per year",
            "last_updated_at": date.today().isoformat(),
            "source_url": f"https://jobs.example/{index}",
        }
        for index in range(count)
    ]


def _build_report(postings, analysis=None, warning=None, coverage=None):
    return build_market_report(
        retrieved_postings=postings,
        verified_postings=postings,
        requested_title="Data Analyst",
        requested_location="Bangalore, India",
        plan={"search_queries": ["Data Analyst"], "assumptions": []},
        questions=[],
        answers={},
        minimum_sample_size=30,
        search_attempts=1,
        api_request_count=5,
        aipipe_analysis=analysis,
        aipipe_warning=warning,
        currency="USD",
        tool_call_count=5,
        analysis_coverage=coverage,
    )


def _evidence_from_prompt(prompt):
    evidence = prompt.split("Evidence: ", 1)[1].split("\nIf you provide", 1)[0]
    return json.loads(evidence)


def test_aipipe_batches_all_250_postings_and_builds_evidence_linked_brief(
    monkeypatch,
):
    sizes = []

    class FakeStructuredModel:
        def invoke(self, prompt):
            evidence = _evidence_from_prompt(prompt)
            sizes.append(len(evidence))
            evidence_id = evidence[0]["evidence_id"]
            return {
                "market_summary": "One bounded batch was reviewed.",
                "demand_findings": [
                    {
                        "finding": "The batch contains active job listings.",
                        "evidence_ids": [evidence_id],
                    }
                ],
                "compensation_findings": [
                    {
                        "finding": "Some listings state an annual salary.",
                        "evidence_ids": [evidence_id],
                    }
                ],
                "skills_findings": [
                    {"finding": "Python is requested.", "evidence_ids": [evidence_id]}
                ],
                "hiring_outlook": "competitive",
                "outlook_reason": "Posting evidence indicates ongoing hiring.",
                "outlook_evidence_ids": [evidence_id],
            }

    class FakeLLM:
        def with_structured_output(self, schema, method):
            assert method == "function_calling"
            return FakeStructuredModel()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    postings = _postings(250)

    analysis, warning = analyze_market_with_aipipe(
        postings, "Data Analyst", "Bangalore, India", batch_size=50
    )
    report = _build_report(postings, analysis, warning, analysis["_coverage"])

    assert sizes == [50, 50, 50, 50, 50]
    assert analysis["_coverage"]["postings_analyzed"] == 250
    assert warning is None
    assert report["postings_analyzed"] == 250
    assert report["hiring_outlook"] == "competitive"
    assert report["median_salary"] == 100000
    assert report["middle_50_range"] == [100000, 100000]
    assert report["salary_disclosure_rate"] == 100
    assert report["skill_metrics"][0]["skill"] == "Python"
    assert report["skill_metrics"][0]["posting_count"] == 250
    assert report["distinct_employers"] == 5
    assert report["top_hiring_employers"][0]["posting_count"] == 50
    valid_ids = {posting["provider_job_id"] for posting in postings}
    for insight in report["insights"]:
        assert set(insight["evidence_ids"]).issubset(valid_ids)


def test_failed_analysis_batch_is_reported_as_partial_coverage(monkeypatch):
    calls = 0

    class FakeStructuredModel:
        def invoke(self, prompt):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError("provider timeout")
            evidence = _evidence_from_prompt(prompt)
            assert len(evidence) == 50
            return {
                "market_summary": "Batch reviewed.",
                "demand_findings": [],
                "compensation_findings": [],
                "skills_findings": [],
                "hiring_outlook": "competitive",
                "outlook_reason": "Evidence-backed batch result.",
                "outlook_evidence_ids": [evidence[0]["evidence_id"]],
            }

    class FakeLLM:
        def with_structured_output(self, schema, method):
            return FakeStructuredModel()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    postings = _postings(250)

    analysis, warning = analyze_market_with_aipipe(
        postings, "Data Analyst", "Bangalore, India", batch_size=50
    )
    report = _build_report(postings, analysis, warning, analysis["_coverage"])

    assert calls == 5
    assert analysis["_coverage"]["postings_analyzed"] == 200
    assert analysis["_coverage"]["batches_failed"] == 1
    assert "batch 2 failed" in warning
    assert report["hiring_outlook"] == "insufficient_data"
    assert any("subset" in item for item in report["warnings"])


def test_zero_verified_postings_never_claim_market_findings():
    report = _build_report([], None, None, {})

    assert report["postings_analyzed"] == 0
    assert report["hiring_outlook"] == "insufficient_data"
    assert report["median_salary"] is None
    assert report["top_skills"] == []
    assert "No retrieved postings could be verified" in report["market_summary"]


def test_deduplication_uses_provider_identity_before_content():
    postings = _postings(1)
    duplicate = {**postings[0], "title": "Different provider title"}
    state = GraphState(
        search_plan=SearchPlan(
            primary_title="Data Analyst",
            geographic_constraints="Bangalore, India",
        ),
        retrieved_postings=[postings[0], duplicate],
    )

    deduplicate_node(state)

    assert len(state.deduplicated_postings) == 1
    assert len(state.unique_relevant_postings) == 1


def test_model_tool_calls_cannot_change_approved_search_location(monkeypatch):
    class FakeModel:
        calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls > 1:
                return type("Response", (), {"tool_calls": []})()
            return type(
                "Response",
                (),
                {
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "name": "search_jobs",
                            "args": {
                                "keywords": "Data Analyst",
                                "location": "Different City",
                                "page": 1,
                            },
                        }
                    ]
                },
            )()

    class FakeLLM:
        def bind_tools(self, *args, **kwargs):
            return FakeModel()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    fallback_calls = []

    def fake_search(arguments):
        fallback_calls.append(arguments)
        return {
            "results": [
                {
                    "provider_job_id": "fallback-job",
                    "title": "Data Analyst",
                    "location": "Bangalore, India",
                }
            ],
            "request_attempts": 1,
        }

    monkeypatch.setattr(
        "app.tools.jooble.search_jobs",
        SimpleNamespace(invoke=fake_search),
    )
    settings = type(
        "Settings",
        (),
        {
            "max_tool_calls": 2,
            "max_postings": 100,
            "jooble_app_key": "test-key",
        },
    )()
    monkeypatch.setattr("app.agent.nodes.get_settings", lambda: settings)
    state = GraphState()

    results, warning = _run_model_directed_jooble_search(
        state,
        query="Data Analyst",
        location="Bangalore, India",
        pages_needed=2,
        target_count=100,
    )

    assert results[0]["provider_job_id"] == "fallback-job"
    assert fallback_calls == [
        {"keywords": "Data Analyst", "location": "Bangalore, India", "page": 1}
    ]
    assert state.api_request_count == 1
    assert [call["status"] for call in state.tool_call_trace] == [
        "rejected",
        "executed",
    ]
    assert warning is not None
    assert "Direct Jooble fallback" not in warning
    assert "Used the approved query and location" in warning


def test_aipipe_failure_uses_direct_jooble_fallback(monkeypatch):
    class FakeModel:
        def invoke(self, messages):
            raise RuntimeError("model unavailable")

    class FakeLLM:
        def bind_tools(self, *args, **kwargs):
            return FakeModel()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    fallback_calls = []

    def fake_search(arguments):
        fallback_calls.append(arguments)
        return {
            "results": [
                {
                    "provider_job_id": "job-1",
                    "title": "Data Analyst",
                    "location": "Bangalore, India",
                }
            ],
            "request_attempts": 1,
        }

    monkeypatch.setattr(
        "app.tools.jooble.search_jobs",
        SimpleNamespace(invoke=fake_search),
    )
    monkeypatch.setattr(
        "app.agent.nodes.get_settings",
        lambda: type(
            "Settings",
            (),
            {
                "max_tool_calls": 2,
                "max_postings": 100,
                "jooble_app_key": "test-key",
            },
        )(),
    )
    state = GraphState()

    results, warning = _run_model_directed_jooble_search(
        state,
        query="Data Analyst",
        location="Bangalore, India",
        pages_needed=2,
        target_count=100,
    )

    assert [posting["provider_job_id"] for posting in results] == ["job-1"]
    assert fallback_calls == [
        {"keywords": "Data Analyst", "location": "Bangalore, India", "page": 1}
    ]
    assert state.tool_call_count == 1
    assert state.api_request_count == 1
    assert warning is not None
    assert "AIPipe search call failed (RuntimeError)" in warning
    assert "approved query and location" in warning


def test_aipipe_findings_with_unknown_evidence_are_rejected(monkeypatch):
    class FakeStructuredModel:
        def invoke(self, prompt):
            return {
                "market_summary": "Unsupported.",
                "demand_findings": [
                    {"finding": "Unsupported claim.", "evidence_ids": ["unknown-id"]}
                ],
                "compensation_findings": [],
                "skills_findings": [],
                "hiring_outlook": None,
                "outlook_reason": "",
            }

    class FakeLLM:
        def with_structured_output(self, schema, method):
            return FakeStructuredModel()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    postings = _postings(1)

    analysis, warning = analyze_market_with_aipipe(
        postings, "Data Analyst", "Bangalore, India", batch_size=1
    )

    assert analysis is not None
    assert analysis["_coverage"]["postings_analyzed"] == 0
    assert analysis["_coverage"]["batches_failed"] == 1
    assert "batch 1 failed (ValueError)" in warning
    assert "unknown-id" not in warning


def test_search_broadening_is_limited_and_keeps_location(monkeypatch):
    settings = type("Settings", (), {"max_search_retries": 2})()
    monkeypatch.setattr("app.agent.nodes.get_settings", lambda: settings)
    state = GraphState(
        search_plan=SearchPlan(
            primary_title="Data Analyst",
            title_variants=[
                "Data Analyst",
                "Business Intelligence Analyst",
                "Reporting Analyst",
            ],
            geographic_constraints="Bangalore, India",
        )
    )

    broaden_search_node(state)
    broaden_search_node(state)
    broaden_search_node(state)

    assert state.search_broadening_attempts == 2
    assert state.search_queries_generated == [
        "Business Intelligence Analyst",
        "Reporting Analyst",
    ]
    assert state.search_plan.geographic_constraints == "Bangalore, India"
    assert state.broadening_decisions[-1] == "Search broadening limit reached."
