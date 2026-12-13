# Interview Readiness

Use these answers to explain the implementation without overstating what has
been demonstrated.

## What runs the workflow?

FastAPI handlers create or resume a typed `GraphState` through
`TalentScoutGraph`. LangGraph owns routing and pauses for clarification and
approval. The current checkpointer is in-memory, so this is not durable across
process restarts or shared across multiple workers.

## What does AIPipe do, and what does it not do?

AIPipe is the configured LLM gateway. It can generate contextual questions,
request the bound Jooble search tool, and return structured findings for
verified posting batches. Python validates the model's tool arguments and
evidence references and calculates report metrics. AIPipe does not fetch jobs
directly, decide graph transitions, verify a posting's location, or calculate
the deterministic totals.

## Why use both a workflow graph and an LLM?

The graph makes pauses, approvals, and bounded routing explicit and resumable.
The LLM is useful for natural-language interpretation and concise
evidence-grounded findings. Deterministic validation and aggregation remain in
Python so model text cannot silently change search constraints or reported
counts.

## How is weak or misleading market data handled?

Jooble snippets are deduplicated and checked against requested role and
location before they contribute to verified metrics. Search broadening is
bounded and does not relax location. Salary is annualized only when supported
and comparable in one currency; skills and outlook are not invented when the
evidence is weak. Results retain explicit coverage and limitations.

## What is actually tested?

The local suite has 28 tests. It covers graph workflow behavior, clarification,
tool-argument validation, mocked Jooble retries, large and partial analysis
batches, evidence IDs, and report calculations. Lint, byte-compilation, and
dependency checks pass. External provider access and production deployment
were not verified by those tests.

## What would you improve before production?

Use a persistent shared LangGraph checkpointer; add authentication and
authorization around run IDs and approvals; add provider health/latency
monitoring and operational alerts; validate live provider contracts safely;
and exercise deployment and browser workflows in a controlled environment.

## Statements to avoid

- Do not say AIPipe or Jooble was live-tested as part of this audit.
- Do not describe the current graph as durable across restarts or workers.
- Do not call a small Jooble sample representative of an entire labor market.
- Do not claim that every job's full description is available; Jooble returns
  short snippets.
- Do not say the platform is "100% verified" based only on passing unit tests.
