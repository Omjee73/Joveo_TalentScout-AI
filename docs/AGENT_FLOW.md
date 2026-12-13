# Agent Flow

## Runtime sequence

The FastAPI endpoints in `app/main.py` call the compiled
`TalentScoutGraph` in `app/agent/graph.py`. Runs are keyed by `run_id`; a user
response resumes the same LangGraph thread.

```text
Browser / API
     |
     v
FastAPI start_run -> GraphState
     |
     v
intake -> assess_clarity
              | missing / vague details
              v
           clarify --(interrupt for answers)--> assess_clarity
              |
              | sufficient request
              v
            plan -> approval --(interrupt for approve/edit/reject)
                       | reject
                       +-------------------------------> END
                       | approve
                       v
                 fetch (AIPipe may request bound Jooble tool)
                       |
                       v
                 deduplicate -> check_coverage
                                    | low coverage + limits permit
                                    v
                               broaden_search -> fetch
                                    |
                                    | covered / no retry left
                                    v
          analyze (structured AIPipe batches) -> aggregate
                   -> generate_brief -> validate_brief -> END
```

## Node responsibilities

| Node | Responsibility |
| --- | --- |
| `intake` | Parse the original request into typed hiring-request state. |
| `assess_clarity` | Determine whether role/location and other required details are specific enough. |
| `clarify` | Ask bounded MCQs and pause the graph for answers; local questions are the fallback. |
| `plan` | Create the proposed search constraints and approved title variants. |
| `approval` | Pause for human approval, edit, or rejection. |
| `fetch` | Request Jooble pages via the model-bound tool workflow, then enforce the approved values and limits in Python. |
| `deduplicate` | Remove duplicate postings and verify role/location and other applicable constraints. |
| `check_coverage` | Decide whether to broaden or proceed to analysis based on verified evidence and configured limits. |
| `broaden_search` | Select the next bounded, pre-approved title variant without loosening location constraints. |
| `analyze` | Send verified postings to AIPipe in typed batches and reject findings with invalid evidence IDs. |
| `aggregate` | Calculate deterministic counts, salary statistics, skill frequencies, and coverage. |
| `generate_brief` | Construct the API/Markdown report from validated data. |
| `validate_brief` | Validate the final report contract and evidence references. |

## Provider boundaries

- **LangGraph** owns state, routing, retries/broadening decisions, and user
  interrupts.
- **AIPipe** supplies language-model responses for questions, tool selection,
  and evidence-grounded batch findings. It does not own HTTP access or final
  numeric aggregation.
- **Jooble** supplies search snippets through `app/tools/jooble.py`.
- **Python** validates inputs and tool calls, filters/deduplicates evidence,
  computes metrics, and validates final output.

## Fallbacks and failure behavior

- Missing AIPipe question generation uses locally generated MCQs; vague answers
  are not accepted as search constraints.
- Missing/failed Jooble access does not generate synthetic postings. Runs fail
  explicitly or retain only earlier successful pages as partial evidence.
- Jooble timeout, connection, and eligible server failures use bounded retries.
  HTTP 429 is not retried.
- Failed or invalid analysis batches lower coverage. Directional outlook is
  withheld unless the sample threshold and required analysis coverage are met.
- Reports state when salary, skills, employer details, or recency cannot be
  supported by available snippets.

## Persistence boundary

The graph uses LangGraph `MemorySaver`. A paused run can be resumed across HTTP
requests handled by the same live process. Restarting that process loses its
checkpoints; separate workers do not share them. Production use requires a
persistent shared checkpointer and appropriate authentication.
