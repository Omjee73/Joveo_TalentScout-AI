# Final Submission Checklist

## Verified in this workspace

- [x] Active website/API request flow is wired to LangGraph.
- [x] Clarification and search-plan approval use graph pauses/resume.
- [x] Jooble tool arguments are checked against the approved plan and bounded
  page/tool/posting limits.
- [x] Coverage-driven search broadening preserves location constraints.
- [x] Analysis is structured and evidence-linked; report metrics are calculated
  deterministically.
- [x] README and audit documents explain architecture, setup, data limitations,
  and provider responsibilities.
- [x] Ruff passes on changed Python files.
- [x] `pytest -q`: 28 passed.
- [x] `compileall` and `pip check` pass in the repository virtual environment.

## Required before claiming a live-ready submission

- [ ] Configure AIPipe and Jooble credentials locally; never commit or paste
  them into documentation.
- [ ] Confirm the AIPipe account has credits and can satisfy the selected
  model's structured-output and tool-call requests.
- [ ] Run a controlled live request through clarification, plan approval,
  Jooble retrieval, analysis, and report validation; capture sanitized output
  and note sample size and limitations.
- [ ] Confirm provider failure and quota behavior in a safe test account or
  environment; do not intentionally exhaust production quotas.
- [ ] Exercise the UI and API in the intended deployment environment.
- [ ] Decide whether the deployment needs durable shared checkpoint storage,
  authentication, and authorization before enabling multiple workers or
  public access.
- [ ] Attach any requested demonstration recording only after it has actually
  been captured and reviewed.

## Release status

**Local implementation and automated verification: complete.**
**Live provider and deployment verification: pending.**

Do not represent this checklist as fully complete until the unchecked items
have evidence recorded by the operator.
