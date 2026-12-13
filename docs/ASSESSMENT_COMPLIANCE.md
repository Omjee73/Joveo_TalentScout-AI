# Assessment Compliance

## Scope and evidence standard

This audit describes the repository implementation and local automated checks.
It does not claim that external services, production deployment, or a live
credentialed run were verified. Statuses distinguish code/test evidence from
manual work still required.

| Area | Status | Evidence and limitation |
| --- | --- | --- |
| Live web/API workflow uses LangGraph | PASS (local) | FastAPI starts and resumes `TalentScoutGraph`; graph tests exercise clarification, approval, search, and report paths. |
| Contextual clarification questionnaire | PASS (local) | Missing request fields drive up to three MCQs per round; local questions remain available when AIPipe cannot provide valid questions. |
| Human search-plan approval | PASS (local) | The graph interrupts for approval; edits are validated and return to approval without fetching. |
| Jooble search orchestration | PASS (mocked) | The model can request only the bound tool; Python validates query, location, page order, and limits. Provider behavior is covered with mocked HTTP responses. |
| Search broadening | PASS (unit) | Bounded, pre-approved title variants can be tried when verified coverage is low; location and other filters are not loosened. |
| Evidence verification and deduplication | PASS (local) | Results are deduplicated and checked for role/location relevance before being counted as verified evidence. |
| Structured AIPipe analysis | PARTIAL / external unverified | Code batches verified postings and validates typed findings and evidence IDs. Mocks test the contract; live model/tool compatibility and account access were not tested in this audit. |
| Salary, skill, employer, and recency reporting | PASS (unit) | Deterministic calculations are covered for available snippets. Missing or incomparable values remain unavailable; snippets may omit details. |
| Error handling and provider fallbacks | PASS (unit) | Local MCQ fallback and bounded Jooble transport retries are tested. Live provider outages/quotas were not induced. |
| Production readiness | NOT READY | Memory-only checkpoints are lost on restart and not shared across workers. Authentication, durable storage, monitoring, and live operational checks remain deployment work. |

## Explicitly unverified

- No live Jooble or AIPipe call was made for this audit. Test credentials and
  real credentials are not used in automated tests.
- AIPipe availability depends on the configured model and account credits. A
  previously observed HTTP 402 is historical context, not a result of this
  verification run.
- No production deployment, browser recording, multi-worker behavior, or live
  market sample was demonstrated.
- A successful test suite does not prove that the configured provider accounts
  can serve the current requests.

## Acceptance interpretation

The application is locally testable and its main workflow is wired. It is not
accurate to call the platform "100% verified" until the manual/live items in
[`FINAL_SUBMISSION_CHECKLIST.md`](./FINAL_SUBMISSION_CHECKLIST.md) are completed
and their outputs are recorded.
