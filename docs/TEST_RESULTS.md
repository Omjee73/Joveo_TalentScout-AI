# Test Results

## Local automated verification

Executed against the repository virtual environment after the current code
changes:

| Command | Result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m ruff format app\agent\nodes.py` (and the other changed Python files) | Passed; no remaining formatting changes |
| `.\.venv\Scripts\python.exe -m ruff check --output-format concise app\agent\nodes.py app\clarification.py app\main.py app\models\__init__.py app\services\market_report.py app\tools\jooble.py tests\test_clarification.py tests\test_market_report.py tests\test_jooble.py` | Passed |
| `.\.venv\Scripts\python.exe -m pytest -q` | **30 passed** |
| `.\.venv\Scripts\python.exe -m compileall -q app tests` | Passed |
| `.\.venv\Scripts\python.exe -m pip check` | Passed: no broken requirements |

## Coverage represented by the tests

- Dynamic/missing-field clarification, invalid model questions, and vague
  role/location answers.
- Search-plan queries preserve both the requested seniority and role title.
- Graph pause/resume, approval and plan editing, paginated fetch, and report
  generation using controlled test doubles.
- Query/location constraints on model-requested Jooble tool calls.
- Direct Jooble fallback when AIPipe search tool calls fail or are invalid;
  fallback uses only the approved query/location and shared call limits.
- Jooble normalization, retry limits, rate-limit handling, and key redaction
  with mocked HTTP responses.
- Large-batch analysis (250 postings), partial batch failures, evidence-ID
  validation, zero verified postings, salary normalization, and conservative
  report limitations.
- Bounded title broadening that preserves the requested location.
- Clear and ambiguous offline graph samples with provider calls disabled.

The test inventory is in `tests/test_clarification.py`,
`tests/test_market_report.py`, and `tests/test_jooble.py`.

## Not covered by these results

All external calls are mocked or bypassed. This run does not verify AIPipe
account credits, the configured model's live structured-output/tool-call
behavior, Jooble credentials, current provider data quality, browser behavior
in a deployed environment, or durability across application restarts.
