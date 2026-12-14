from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import main
from app.agent import nodes
from app.agent.graph import TalentScoutGraph
from app.agent.state import GraphState, HiringRequest, SearchPlan
from app.clarification import (
    fallback_questions,
    generate_questions,
    is_specific_answer,
    parse_questions,
)
from app.services.market_report import (
    analyze_market_with_aipipe,
    data_limitations,
    extract_top_skills,
    matches_requested_location,
    matches_requested_role,
    parse_salary_observations,
    salary_summary,
)


def _install_test_graph(monkeypatch, **overrides):
    settings = {
        "enable_demo_mode": False,
        "target_postings": 100,
        "min_relevant_postings": 30,
        "max_postings": 300,
        "max_tool_calls": 12,
        "max_clarification_rounds": 2,
        "max_search_retries": 2,
        "batch_size": 50,
        "max_transport_retries": 2,
        "jooble_app_key": "test-key",
        "request_timeout_seconds": 30,
        "ai_pipe_model": "test-model",
        "app_env": "test",
        "app_host": "127.0.0.1",
        "app_port": 7860,
    }
    settings.update(overrides)
    test_settings = SimpleNamespace(**settings)
    monkeypatch.setattr(main, "get_settings", lambda: test_settings)
    monkeypatch.setattr(nodes, "get_settings", lambda: test_settings)
    graph = TalentScoutGraph(demo_mode=test_settings.enable_demo_mode)
    monkeypatch.setattr(
        main,
        "get_graph_instance",
        lambda demo_mode=False: graph,
    )
    return test_settings, graph


def test_fallback_questions_match_missing_request_details():
    questions = fallback_questions("Data Analyst", "Bangalore", "")

    fields = [question["field"] for question in questions]
    assert fields == ["country", "seniority", "work_arrangement"]
    assert questions[0]["options"][0] == "India"


def test_fallback_questions_disambiguate_generic_role_and_missing_location():
    questions = fallback_questions("Engineer", "", "")

    fields = [question["field"] for question in questions]
    assert fields[:2] == ["role", "location"]
    assert len(questions) <= 3
    assert all(question["options"] for question in questions)


def test_vague_role_and_location_answers_are_not_specific():
    assert not is_specific_answer("role", "Any role")
    assert not is_specific_answer("role", "Engineer")
    assert not is_specific_answer("location", "not sure")
    assert is_specific_answer("location", "Remote / anywhere")
    assert is_specific_answer("seniority", "Any level")


def test_aipipe_questions_are_restricted_to_missing_fields(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt):
            return SimpleNamespace(
                content='{"questions":[{"field":"location","question":"Where?",'
                '"options":["London","Paris"]}]}'
            )

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    questions, warning = generate_questions(
        "Data Analyst, Bangalore, India",
        "Data Analyst",
        "Bangalore",
        "India",
        seniority="",
        work_arrangement="Remote",
    )

    assert warning is None
    assert [question["field"] for question in questions] == ["seniority"]


def test_parse_questions_rejects_unknown_fields_and_bad_options():
    content = """```json
    {"questions": [
      {"field": "salary", "question": "Salary?", "options": ["low", "high"]},
      {"field": "seniority", "question": "Level?", "options": ["Junior", "Senior"]}
    ]}
    ```"""

    questions = parse_questions(content)

    assert len(questions) == 1
    assert questions[0]["id"] == "seniority"
    assert questions[0]["allow_custom"] is True


def test_generate_questions_uses_aipipe_response(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt):
            return SimpleNamespace(
                content='{"questions":[{"field":"seniority","question":"Level?",'
                '"options":["Junior","Senior","Other"]}]}'
            )

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    questions, warning = generate_questions(
        "Data Analyst, Bangalore", "Data Analyst", "Bangalore", ""
    )

    assert warning is None
    assert [question["field"] for question in questions] == ["seniority"]
    assert questions[0]["options"] == ["Junior", "Senior"]


def test_aipipe_market_analysis_surfaces_insufficient_credits(monkeypatch):
    class PaymentRequiredError(Exception):
        status_code = 402

    class FakeLLM:
        def with_structured_output(self, *args, **kwargs):
            raise PaymentRequiredError()

    monkeypatch.setattr("app.llm.build_llm", lambda: FakeLLM())
    analysis, warning = analyze_market_with_aipipe(
        [{"provider_job_id": "job-1"}], "Data Analyst", "Bangalore"
    )

    assert analysis is None
    assert warning == "AIPipe returned HTTP 402; provider credits may be unavailable."


def test_approval_is_rejected_until_questionnaire_creates_a_plan(monkeypatch):
    _install_test_graph(monkeypatch)
    monkeypatch.setattr(
        "app.clarification.generate_questions",
        lambda *args, **kwargs: (
            fallback_questions("Data Analyst", "Bangalore", ""),
            None,
        ),
    )

    client = TestClient(main.app)
    started = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore"},
    )
    run_id = started.json()["run_id"]
    response = client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"action": "approve"}},
    )

    assert response.status_code == 409
    assert response.json()["detail"].startswith("Clarification answers")


def test_search_plan_query_keeps_role_when_seniority_is_specified(monkeypatch):
    settings = SimpleNamespace(target_postings=100)
    monkeypatch.setattr(nodes, "get_settings", lambda: settings)
    for title, expected_query in (
        ("Data Analyst", "senior Data Analyst"),
        ("Senior Data Analyst", "Senior Data Analyst"),
        ("Leadership Analyst", "lead Leadership Analyst"),
    ):
        state = GraphState(
            hiring_request=HiringRequest(
                title=title,
                seniority="lead" if title.startswith("Leadership") else "senior",
            )
        )

        nodes.plan_node(state)

        assert state.search_plan is not None
        assert state.search_plan.search_queries == [expected_query]


def test_unknown_run_lookup_returns_not_found(monkeypatch):
    _install_test_graph(monkeypatch)
    response = TestClient(main.app).get("/api/runs/unknown-run")

    assert response.status_code == 200
    assert response.json()["status"] == "not_found"


def test_skill_extraction_uses_word_boundaries():
    postings = [
        {"title": "", "description": "A capability-driven position."},
        {"title": "Data Analyst", "description": "Python, SQL, and Power BI required."},
    ]

    skills = extract_top_skills(postings)

    assert "API" not in skills
    assert set(skills) == {"Python", "SQL", "Power BI"}


def test_salary_parser_annualizes_values_and_keeps_currencies_separate():
    postings = [
        {"salary": "$80,000 - $100,000 per year", "description": ""},
        {"salary": "₹100,000 per month", "description": ""},
    ]

    observations = parse_salary_observations(postings)
    mixed_median, mixed_currency, _ = salary_summary(observations)
    usd_median, usd_currency, _ = salary_summary(observations[:1])

    assert observations[0]["values"] == [90000]
    assert observations[1]["values"] == [1200000]
    assert mixed_median is None
    assert mixed_currency is None
    assert usd_median == 90000
    assert usd_currency == "USD"


def test_report_limitations_explain_weak_provider_evidence():
    postings = [
        {"title": "Business Analyst", "location": "India", "publication_date": ""}
    ]

    notes = data_limitations(postings, "Data Analyst", "Bangalore, India", 30, [], [])

    assert any("Small sample" in note for note in notes)
    assert any("Location precision" in note for note in notes)
    assert any("their titles did not verify" in note for note in notes)
    assert any("No comparable salary disclosures" in note for note in notes)
    assert any("No supported skills" in note for note in notes)


def test_location_matching_rejects_similar_but_wrong_provider_locations():
    assert not matches_requested_location({"location": "Indiana"}, "Bangalore, India")
    assert not matches_requested_location({"location": "India"}, "Bangalore, India")
    assert matches_requested_location(
        {"location": "Bengaluru, India"}, "Bangalore, India"
    )
    assert matches_requested_location({"location": "India"}, "India")


def test_role_matching_requires_all_requested_terms():
    assert matches_requested_role({"title": "Senior Data Analyst"}, "Data Analyst")
    assert not matches_requested_role({"title": "Data Engineer"}, "Data Analyst")


def test_langgraph_runs_clarification_approval_and_report(monkeypatch):
    _install_test_graph(monkeypatch)
    question_data = [
        {
            "id": "country",
            "field": "country",
            "question": "Which country is Bangalore in?",
            "options": ["India", "United Kingdom"],
            "allow_custom": True,
            "custom_label": "Enter another country",
        },
        {
            "id": "seniority",
            "field": "seniority",
            "question": "What level should we target?",
            "options": ["Junior", "Senior"],
            "allow_custom": True,
            "custom_label": "Enter another seniority level",
        },
        {
            "id": "work_arrangement",
            "field": "work_arrangement",
            "question": "Work arrangement?",
            "options": ["Remote", "Hybrid"],
            "allow_custom": True,
            "custom_label": "Enter another work arrangement",
        },
    ]

    def generate_test_questions(
        request_text,
        title,
        location,
        country,
        seniority="",
        work_arrangement="",
        use_ai=True,
    ):
        if country and seniority and work_arrangement:
            return [], None
        return question_data, "Using test questions."

    monkeypatch.setattr(
        "app.clarification.generate_questions",
        generate_test_questions,
    )
    sample_postings = [
        {
            "provider_job_id": "job-1",
            "title": "Senior Data Analyst",
            "employer": "Example Co",
            "location": "Bengaluru, India",
            "description": "A short remote provider snippet mentioning Python and SQL.",
            "salary": "",
            "publication_date": "2026-12-01",
            "source_url": "https://jooble.org/jdp/job-1",
        }
    ]

    def fake_search(state, query, location, pages_needed, target_count):
        state.api_request_count += 1
        state.tool_call_count += 1
        state.tool_call_trace.append(
            {
                "tool_name": "search_jobs",
                "tool_call_id": "test-call",
                "arguments": {"keywords": query, "location": location, "page": 1},
                "status": "executed",
                "postings_returned": len(sample_postings),
            }
        )
        return sample_postings, None

    monkeypatch.setattr(nodes, "_run_model_directed_jooble_search", fake_search)
    monkeypatch.setattr(
        nodes,
        "analyze_market_with_aipipe",
        lambda postings, title, location, batch_size: (
            {
                "batches": [],
                "_coverage": {
                    "postings_total": len(postings),
                    "postings_analyzed": len(postings),
                    "batches_succeeded": 0,
                    "batches_failed": 0,
                },
            },
            None,
        ),
    )
    client = TestClient(main.app)

    started_response = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore"},
    )
    assert started_response.status_code == 201
    started = started_response.json()
    run_id = started["run_id"]
    assert started["status"] == "awaiting_clarification"
    assert len(started["questions"]) == 3
    page = client.get(f"/clarify?run_id={run_id}")
    assert "Using test questions." in page.text
    assert 'name="answer_country"' in page.text
    assert "Which country is Bangalore in?" in page.text

    planned = client.post(
        f"/api/runs/{run_id}/resume",
        json={
            "answers": {
                "country": "India",
                "seniority": "Senior",
                "work_arrangement": "Remote",
            }
        },
    )
    assert planned.status_code == 200
    assert planned.json()["status"] == "search_plan_pending"
    plan = planned.json()["search_plan"]
    assert plan["primary_title"] == "Data Analyst"
    assert plan["geographic_constraints"] == "Bangalore, India"

    report_response = client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"action": "approve"}},
    )

    assert report_response.status_code == 200
    brief = report_response.json()["brief"]
    assert brief["hiring_outlook"] == "insufficient_data"
    assert brief["postings_retrieved"] == 3
    assert brief["postings_analyzed"] == 1
    assert brief["postings_unique"] == 1
    assert brief["distinct_employers"] == 1
    assert brief["median_salary"] is None
    assert brief["salary_disclosure_rate"] == 0
    assert brief["top_skills"] == ["Python", "SQL"]
    assert brief["sample_postings"][0]["title"] == "Senior Data Analyst"
    assert report_response.json()["status"] == "completed_with_warnings"
    fetched = client.get(f"/api/runs/{run_id}/report.json")
    assert fetched.status_code == 200
    assert fetched.json()["postings_analyzed"] == 1


def test_langgraph_plan_edit_returns_to_approval_without_searching(monkeypatch):
    _install_test_graph(monkeypatch)
    monkeypatch.setattr(
        "app.clarification.generate_questions",
        lambda *args, **kwargs: ([], None),
    )
    client = TestClient(main.app)
    started = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore, India, Senior Remote"},
    )
    run_id = started.json()["run_id"]
    assert started.json()["status"] == "search_plan_pending"

    edited = client.post(
        f"/api/runs/{run_id}/resume",
        json={
            "answers": {
                "action": "edit",
                "plan": {
                    "primary_title": "Senior Data Analyst",
                    "geographic_constraints": "Bengaluru, India",
                    "target_posting_count": 80,
                },
            }
        },
    )
    assert edited.status_code == 200
    assert edited.json()["status"] == "search_plan_pending"
    assert edited.json()["search_plan"]["primary_title"] == "Senior Data Analyst"
    assert edited.json()["search_plan"]["geographic_constraints"] == "Bengaluru, India"
    assert edited.json()["search_plan"]["target_posting_count"] == 80
    assert edited.json()["search_plan"]["edited"] is True

    invalid_edit = client.post(
        f"/api/runs/{run_id}/resume",
        json={
            "answers": {
                "action": "edit",
                "plan": {"target_posting_count": 0},
            }
        },
    )
    assert invalid_edit.status_code == 400

    rejected = client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"action": "reject"}},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"


def test_graph_fetch_paginates_to_approved_target(monkeypatch):
    _install_test_graph(monkeypatch)
    pages = []

    def fake_search(state, query, location, pages_needed, target_count):
        for page in range(1, pages_needed + 1):
            pages.append(page)
            state.api_request_count += 1
            state.tool_call_count += 1
            state.tool_call_trace.append(
                {"tool_name": "search_jobs", "arguments": {"page": page}}
            )
        return [
            {
                "provider_job_id": f"job-{page}-{index}",
                "title": "Data Analyst",
                "location": "Bangalore, India",
            }
            for page in pages
            for index in range(50)
        ], None

    monkeypatch.setattr(nodes, "_run_model_directed_jooble_search", fake_search)
    state = GraphState(
        run_id="pages",
        search_plan=SearchPlan(
            primary_title="Data Analyst",
            geographic_constraints="Bangalore, India",
            target_posting_count=100,
            search_queries=["Data Analyst"],
            approved=True,
        ),
    )

    result = nodes.fetch_node(state)

    assert pages == [1, 2]
    assert result.api_request_count == 2
    assert len(result.retrieved_postings) == 100


def test_aipipe_market_analysis_runs_for_any_verified_sample(monkeypatch):
    settings = SimpleNamespace(min_relevant_postings=2, batch_size=50)
    monkeypatch.setattr(nodes, "get_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(
        nodes,
        "analyze_market_with_aipipe",
        lambda postings, title, location, batch_size: (
            calls.append((len(postings), title, location))
            or (
                {
                    "batches": [],
                    "_coverage": {
                        "postings_total": len(postings),
                        "postings_analyzed": len(postings),
                        "batches_succeeded": 0,
                        "batches_failed": 0,
                    },
                },
                None,
            )
        ),
    )
    state = GraphState(
        search_plan=SearchPlan(
            primary_title="Data Analyst",
            geographic_constraints="Bangalore, India",
        ),
        unique_relevant_postings=[{"title": "Data Analyst"}],
    )

    nodes.analyze_node(state)
    assert calls == [(1, "Data Analyst", "Bangalore, India")]
    assert state.aipipe_analysis is not None

    state.unique_relevant_postings.append({"title": "Senior Data Analyst"})
    nodes.analyze_node(state)
    assert calls == [
        (1, "Data Analyst", "Bangalore, India"),
        (2, "Data Analyst", "Bangalore, India"),
    ]
