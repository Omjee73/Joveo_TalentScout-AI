from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import main
from app.clarification import fallback_questions, generate_questions, parse_questions


def test_fallback_questions_match_missing_request_details():
    questions = fallback_questions("Data Analyst", "Bangalore", "")

    fields = [question["field"] for question in questions]
    assert fields == ["country", "seniority", "work_arrangement"]
    assert questions[0]["options"][0] == "India"


def test_fallback_questions_disambiguate_generic_role_and_missing_location():
    questions = fallback_questions("Engineer", "", "")

    fields = [question["field"] for question in questions]
    assert fields[:2] == ["role", "location"]
    assert all(question["options"] for question in questions)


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
    class PaymentRequired(Exception):
        status_code = 402

    class FakeLLM:
        def invoke(self, prompt):
            raise PaymentRequired()

    monkeypatch.setattr(main, "build_llm", lambda: FakeLLM())
    analysis, warning = main._analyze_market_with_aipipe([], "Data Analyst", "Bangalore")

    assert analysis is None
    assert warning == "AIPipe returned HTTP 402: the OpenRouter account needs credits."


def test_approval_is_rejected_until_questionnaire_creates_a_plan(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(enable_demo_mode=False, target_postings=100),
    )
    main._run_store.clear()
    main._run_store["waiting"] = {
        "request": "Data Analyst, Bangalore",
        "status": "awaiting_clarification",
        "questions": [],
    }

    response = TestClient(main.app).post(
        "/api/runs/waiting/resume",
        json={"answers": {"action": "approve"}},
    )

    assert response.status_code == 409
    assert main._run_store["waiting"]["status"] == "awaiting_clarification"


def test_skill_extraction_uses_word_boundaries():
    postings = [
        {"title": "", "description": "A capability-driven position."},
        {"title": "Data Analyst", "description": "Python, SQL, and Power BI required."},
    ]

    skills = main._extract_top_skills(postings)

    assert "API" not in skills
    assert set(skills) == {"Python", "SQL", "Power BI"}


def test_salary_parser_annualizes_values_and_keeps_currencies_separate():
    postings = [
        {"salary": "$80,000 - $100,000 per year", "description": ""},
        {"salary": "₹100,000 per month", "description": ""},
    ]

    observations = main._parse_salary_observations(postings)
    mixed_median, mixed_currency, _ = main._salary_summary(observations)
    usd_median, usd_currency, _ = main._salary_summary(observations[:1])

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

    notes = main._data_limitations(postings, "Data Analyst", "Bangalore, India", 30, [], [])

    assert any("Small sample" in note for note in notes)
    assert any("Location precision" in note for note in notes)
    assert any("their titles did not verify" in note for note in notes)
    assert any("No comparable salary disclosures" in note for note in notes)
    assert any("No supported skills" in note for note in notes)


def test_location_matching_rejects_similar_but_wrong_provider_locations():
    assert not main._matches_requested_location(
        {"location": "Indiana"}, "Bangalore, India"
    )
    assert not main._matches_requested_location(
        {"location": "India"}, "Bangalore, India"
    )
    assert main._matches_requested_location(
        {"location": "Bengaluru, India"}, "Bangalore, India"
    )
    assert main._matches_requested_location(
        {"location": "India"}, "India"
    )


def test_role_matching_requires_all_requested_terms():
    assert main._matches_requested_role(
        {"title": "Senior Data Analyst"}, "Data Analyst"
    )
    assert not main._matches_requested_role(
        {"title": "Data Engineer"}, "Data Analyst"
    )


def test_small_live_search_report_is_evidence_limited(monkeypatch):
    sample_postings = [
        {
            "provider_job_id": "job-1",
            "title": "Business Analyst",
            "employer": "Example Co",
            "location": "India",
            "description": "A short provider snippet mentioning capability.",
            "salary": "",
            "publication_date": "2026-12-01",
            "source_url": "https://jooble.org/jdp/job-1",
        }
    ]
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(
            enable_demo_mode=False,
            target_postings=100,
            min_relevant_postings=30,
        ),
    )
    monkeypatch.setattr(
        main,
        "generate_questions",
        lambda *args, **kwargs: (
            [
                {
                    "id": "seniority",
                    "field": "seniority",
                    "question": "Seniority?",
                    "options": ["Junior", "Senior"],
                    "allow_custom": True,
                }
            ],
            None,
        ),
    )
    monkeypatch.setattr(
        "app.tools.jooble.search_jobs",
        SimpleNamespace(
            invoke=lambda *args, **kwargs: {
                "results": sample_postings,
                "count": 1,
            }
        ),
    )
    main._run_store.clear()
    client = TestClient(main.app)

    started = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore, IN"},
    ).json()
    run_id = started["run_id"]
    client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"seniority": "Senior"}},
    )
    report_response = client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"action": "approve"}},
    )

    assert report_response.status_code == 200
    brief = report_response.json()["brief"]
    assert brief["hiring_outlook"] == "insufficient_data"
    assert brief["postings_retrieved"] == 1
    assert brief["postings_analyzed"] == 0
    assert brief["distinct_employers"] == 0
    assert brief["median_salary"] is None
    assert brief["salary_disclosure_rate"] == 0
    assert brief["top_skills"] == []
    assert brief["sample_postings"][0]["title"] == "Business Analyst"
    assert any("excluded because Jooble did not verify" in note for note in brief["data_limitations"])


def test_questionnaire_ui_and_resume_use_dynamic_answers(monkeypatch):
    question_data = [
        {
            "id": "country",
            "field": "country",
            "question": "Which country is Bangalore in?",
            "options": ["India", "United Kingdom"],
            "allow_custom": True,
        },
        {
            "id": "seniority",
            "field": "seniority",
            "question": "What level should we target?",
            "options": ["Junior", "Senior"],
            "allow_custom": True,
        },
    ]
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(enable_demo_mode=False, target_postings=100),
    )
    monkeypatch.setattr(
        main,
        "generate_questions",
        lambda *args, **kwargs: (
            question_data,
            "AIPipe is out of credits; using local questions.",
        ),
    )
    main._run_store.clear()
    client = TestClient(main.app)

    start = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert start.status_code == 201
    run_id = start.json()["run_id"]
    assert start.json()["status"] == "awaiting_clarification"
    assert start.json()["questions"][0]["options"] == ["India", "United Kingdom"]

    page = client.get(f"/clarify?run_id={run_id}")
    assert "Which country is Bangalore in?" in page.text
    assert 'name="answer_country"' in page.text
    assert "AIPipe is out of credits" in page.text

    resumed = client.post(
        f"/api/runs/{run_id}/resume",
        json={"answers": {"country": "India", "seniority": "Senior"}},
    )
    assert resumed.status_code == 200
    plan = resumed.json()["search_plan"]
    assert plan["primary_title"] == "Data Analyst"
    assert plan["geographic_constraints"] == "Bangalore, India"
    assert plan["country_code"] == "IN"
    assert plan["seniority"] == "Senior"
