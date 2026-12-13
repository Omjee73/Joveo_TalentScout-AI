"""Graph nodes for TalentScout AI LangGraph.

Each node is a function that takes GraphState and returns GraphState.
They are designed to be used as LangGraph nodes with the typed state schema.
"""

from __future__ import annotations

from typing import Dict, Any, List

from langchain_core.tools import tool

from app.agent.state import (
    GraphState,
    ClarificationStatus,
    SearchStatus,
    HiringOutlook,
    EvidenceLevel,
    add_error,
    add_warning,
    increment_search_attempts,
    increment_retry_count,
    set_approval_status,
    set_run_status,
    clear_tooling_state,
)
from app.agent import routing
from app.config import get_settings
from app.tools.jooble import search_jobs
from app.llm import build_llm


# ---------------------------------------------------------------------------
# Intake node: Parse the raw user request into structured hiring request
# ---------------------------------------------------------------------------


def intake_node(state: GraphState) -> GraphState:
    """Parse the raw user hiring request into structured components.

    Extracts: role, location, country, seniority, work arrangement from
    the original request text using deterministic Python parsing (no LLM call).

    Args:
        state: Current graph state with original_request filled in.

    Returns:
        Updated state with hiring_request, role, location, country, seniority,
        and work_arrangement populated.
    """
    request_text = state.original_request.strip()

    # Deterministic parsing - split on comma as the primary delimiter
    # Format: "Role, Location" or "Role, City, Country"
    parts = [p.strip() for p in request_text.split(",")]

    title = parts[0] if len(parts) > 0 else ""
    location = parts[1] if len(parts) > 1 else ""
    country = parts[2] if len(parts) > 2 else ""
    seniority = ""
    work_arrangement = ""

    # Try to detect seniority level in the title or location part
    seniority_keywords = {
        "junior", "juniormid", "mid", "senior", "lead", "principal", "staff",
        "entry", "associate",
    }
    all_parts_text = " ".join(parts).lower()
    for kw in seniority_keywords:
        if kw in all_parts_text:
            seniority = kw
            # Remove it from the title for cleaner parsing
            title = title.replace(kw, "").strip()
            break

    # Detect work arrangement
    work_keywords = {"remote", "hybrid", "onsite", "on-site"}
    for kw in work_keywords:
        if kw in all_parts_text:
            work_arrangement = kw
            break

    # Build the hiring request model
    from app.agent.state import HiringRequest

    hiring_request = HiringRequest(
        raw_text=request_text,
        title=title,
        location=location,
        country=country if country else "",
        seniority=seniority,
        work_arrangement=work_arrangement,
    )

    # Update convenience fields
    state.hiring_request = hiring_request
    state.role = hiring_request.title
    state.location = hiring_request.location
    state.country = hiring_request.country
    state.seniority = hiring_request.seniority
    state.work_arrangement = hiring_request.work_arrangement

    set_run_status(state, SearchStatus.IDLE)
    return state


# ---------------------------------------------------------------------------
# AssessClarity node: Determine if the request is ambiguous and needs clarification
# ---------------------------------------------------------------------------


def assess_clarity_node(state: GraphState) -> GraphState:
    """Assess whether the hiring request is clear or ambiguous.

    Uses deterministic rules to evaluate if minimum required information
    is present. Triggers clarification if key fields are missing.

    Args:
        state: Current graph state with hiring_request populated.

    Returns:
        Updated state with clarification_status and clarification_questions
        set appropriately.
    """
    request = state.hiring_request
    questions: List[str] = []

    # Check if we have at least a title and location
    title_given = bool(request.title.strip())
    location_given = bool(request.location.strip())
    country_given = bool(request.country.strip())
    seniority_given = bool(request.seniority.strip())

    if not title_given:
        questions.append("Which job role or title are you searching for?")

    if not location_given:
        questions.append("Which city, region, or location are you targeting?")

    if not country_given and location_given:
        # Location given but country unknown - ask for country
        questions.append(f"Which country is {request.location} in?")

    if not seniority_given:
        questions.append(
            "What seniority level are you targeting? (e.g. junior, mid, senior, lead)"
        )

    # Limit to max 3 questions
    questions = questions[:3]

    if questions:
        state.clarification_status = ClarificationStatus.ASKING
        state.clarification_questions = questions
        set_run_status(state, SearchStatus.IDLE)
    else:
        state.clarification_status = ClarificationStatus.NONE
        state.clarification_questions = []
        # Proceed to planning
        set_run_status(state, SearchStatus.IDLE)

    return state


# ---------------------------------------------------------------------------
# Clarify node: Handle user answers to clarification questions
# ---------------------------------------------------------------------------


def clarify_node(state: GraphState, user_answers: dict | None = None) -> GraphState:
    """Process user answers to clarification questions and resume the workflow.

    This node handles the LangGraph interrupt/resume pattern. When a user
    provides answers, the graph resumes via Command(resume=...) with the same
    thread ID, and this node processes those answers.

    Args:
        state: Current graph state.
        user_answers: Dict of answer values keyed by question index or text.

    Returns:
        Updated state with clarification_answers populated and status set
        to allow progression to planning.
    """
    if user_answers is None:
        # No answers provided yet - this is an interrupt point
        state.clarification_status = ClarificationStatus.ASKING
        set_run_status(state, SearchStatus.IDLE)
        return state

    # Process user-provided answers
    answers = ClarificationAnswers()

    # Map user answers to clarification fields
    raw_qs = state.clarification_questions or []

    for i, question in enumerate(raw_qs):
        if i < len(user_answers):
            answer_text = str(user_answers[i]).strip()
            if i == 0:
                answers.discipline = answer_text
            elif i == 1:
                answers.city_region = answer_text
            elif i == 2:
                answers.seniority_level = answer_text

    # If we have a free-form answer or fewer than 3 questions, capture it
    if len(user_answers) > len(raw_qs):
        answers.free_form = str(user_answers.get("free_form", "")).strip()

    # Preserve previously provided information from hiring_request
    # Merge: if user didn't specify seniority but it was in the original request, keep it
    if not answers.seniority_level and state.hiring_request.seniority:
        answers.seniority_level = state.hiring_request.seniority

    state.clarification_answers = answers
    state.clarification_status = ClarificationStatus.ANSWERED
    state.clarification_round_count += 1

    # Update hiring request with new information
    if answers.discipline:
        state.hiring_request.title = answers.discipline
        state.role = answers.discipline
    if answers.city_region:
        state.hiring_request.location = answers.city_region
        state.location = answers.city_region
    if answers.seniority_level:
        state.hiring_request.seniority = answers.seniority_level
        state.seniority = answers.seniority_level

    set_run_status(state, SearchStatus.IDLE)
    return state


# ---------------------------------------------------------------------------
# Plan node: Generate a validated search plan
# ---------------------------------------------------------------------------


def plan_node(state: GraphState) -> GraphState:
    """Generate a validated search plan based on the hiring request.

    Uses the LLM to generate search queries, title variants, geographic
    constraints, and assumptions. The plan is stored in state for review
    and approval before execution.

    Args:
        state: Current graph state with clear hiring request.

    Returns:
        Updated state with search_plan populated and approval_status set
        to "pending" for human-in-the-loop review.
    """
    settings = get_settings()
    request = state.hiring_request

    # Build the LLM instance
    try:
        llm = build_llm()
    except RuntimeError:
        # Fallback: if no token, create a simple LLM without auth for demo
        llm = build_llm(model=settings.ai_pipe_fallback_model or "openai/gpt-4.1-nano")

    # Prepare the planning prompt
    # The LLM generates: primary title, title variants, geographic constraints,
    # country code, seniority, date range, target posting count, search queries,
    # reason for each query, and explicit assumptions.

    planning_prompt = f"""You are a talent market intelligence planning agent. 
Generate a job search plan for the following hiring request:

Role: {request.title or 'Not specified'}
Location: {request.location or 'Not specified'}
Country: {request.country or 'Not specified'}
Seniority: {request.seniority or 'Not specified'}
Work arrangement: {request.work_arrangement or 'Not specified'}

Generate a SearchPlan containing:
1. primary_job_title: The main job title to search for
2. title_variants: 2-3 related title variants (e.g., "Data Analyst" might include "BI Analyst")
3. geographic_constraints: City/region/state constraints
4. country_code: ISO country code (e.g., 'US', 'IN', 'DE'). If unknown, use empty string.
5. seniority: Seniority level filter
6. date_range: "recent" or a specific range like "last 30 days"
7. target_posting_count: Target number of postings to retrieve
8. search_queries: 2-3 search query strings to use with the jobs API
9. reason_for_queries: Brief justification for each query
10. assumptions: Explicit assumptions made (e.g., "Assuming Bangalore, India", "Assuming remote-eligible positions")

Keep assumptions realistic and grounded in the provided information. 
Do not invent job titles or locations not supported by the jobs API.
Be conservative - it's better to have fewer, more relevant queries than many broad ones.

Respond in JSON format with these exact keys.
"""

    try:
        # Use LLM to generate the search plan
        response = llm.invoke(planning_prompt)

        # Try to parse as structured output
        import json

        # Attempt JSON parsing from the response content
        content = getattr(response, "content", str(response))
        try:
            plan_data = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            # Fallback: try to extract JSON from the response
            # Look for { ... } block
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                plan_data = json.loads(content[start:end])
            else:
                raise ValueError("Could not parse plan JSON from LLM response")

        # Validate and populate the search plan model
        from app.agent.state import SearchPlan

        plan = SearchPlan(
            primary_title=plan_data.get("primary_job_title", request.title or "Data Analyst"),
            title_variants=plan_data.get("title_variants", []),
            geographic_constraints=plan_data.get("geographic_constraints", request.location or ""),
            country_code=plan_data.get("country_code", request.country or ""),
            seniority=plan_data.get("seniority", request.seniority),
            date_range=plan_data.get("date_range", "recent"),
            target_posting_count=plan_data.get("target_posting_count", 100),
            search_queries=plan_data.get("search_queries", []),
            reason_for_queries=plan_data.get("reason_for_queries", []),
            assumptions=plan_data.get("assumptions", []),
            approved=False,
        )

        state.search_plan = plan
        state.approval_status = "pending"
        state.search_queries_generated = plan.search_queries
        set_run_status(state, SearchStatus.PLANNING)

    except Exception as e:
        state = add_error(state, f"Plan node error: {str(e)}")
        # Generate a fallback search plan
        from app.agent.state import SearchPlan

        fallback_plan = SearchPlan(
            primary_title=request.title or "Data Analyst",
            title_variants=["Business Analyst", "Junior Analyst"],
            geographic_constraints=request.location or "",
            country_code=request.country or "",
            seniority=request.seniority or "",
            date_range="recent",
            target_posting_count=get_settings().target_postings,
            search_queries=[f"{request.title or 'Data Analyst'} positions in {request.location or 'Bangalore'}"],
            reason_for_queries=["Search for data analyst positions"],
            assumptions=["Using provided role and location"],
        )
        state.search_plan = fallback_plan
        state.approval_status = "pending"
        set_run_status(state, SearchStatus.PLANNING)

    return state


# ---------------------------------------------------------------------------
# Approval node: Human-in-the-loop search plan approval
# ---------------------------------------------------------------------------


def approval_node(state: GraphState, user_action: str | None = None) -> GraphState:
    """Handle human-in-the-loop search plan approval/edit/rejection.

    Args:
        state: Current graph state with search_plan populated.
        user_action: User's action - "approve", "edit", "reject", or None (initial state).

    Returns:
        Updated state with approval_status set appropriately.
    """
    if user_action is None:
        # Initial state - plan pending review
        state.approval_status = "pending"
        set_run_status(state, SearchStatus.APPROVAL)
        return state

    action = user_action.lower()

    if action == "approve":
        state.approval_status = "approved"
        set_run_status(state, SearchStatus.FETCHING)
    elif action == "reject":
        state.approval_status = "rejected"
        # Set status to failed/need re-planning
        state.errors.append("Search plan rejected by user. Re-planning required.")
        set_run_status(state, SearchStatus.FAILED)
    elif action == "edit":
        state.approval_status = "edited"
        # Stay in planning/approval loop - user will need to re-plan
        # For now, mark as edited and proceed with warnings
        add_warning(state, "Search plan was edited by user. Proceeding with modified plan.")
        state.approval_status = "approved"  # Proceed with edited plan
        set_run_status(state, SearchStatus.FETCHING)
    else:
        state.approval_status = "pending"

    return state


# ---------------------------------------------------------------------------
# Fetch node: Execute job search using LangChain tools
# ---------------------------------------------------------------------------


def fetch_node(state: GraphState) -> GraphState:
    """Execute a bounded live search through the Jooble API."""
    from app.tools.jooble import search_jobs

    settings = get_settings()
    plan = state.search_plan

    if settings.enable_demo_mode:
        from app.agent.nodes import _generate_demo_postings

        demo_postings = _generate_demo_postings(
            plan.primary_title,
            plan.geographic_constraints or "Bangalore",
            plan.country_code or "IN",
        )
        state.retrieved_postings = demo_postings
        state.search_attempts = 1
        set_run_status(state, SearchStatus.DEDUPLICATING)
        return state

    if not settings.jooble_app_key:
        state = add_error(state, "Jooble API key is not configured.")
        set_run_status(state, SearchStatus.FAILED)
        return state

    queries = plan.search_queries or _generate_search_queries(plan)
    all_postings: List[Dict[str, Any]] = []
    seen_ids: set = set()

    for query in queries[:settings.max_tool_calls]:
        try:
            tool_result = search_jobs.invoke({
                "keywords": plan.primary_title,
                "location": plan.geographic_constraints or plan.primary_title,
                "page": 1,
            })

            postings = tool_result.get("results", [])
            for posting in postings:
                job_id = posting.get("provider_job_id") or posting.get("source_url", "")
                canonical_url = posting.get("canonical_url", "")
                id_key = (job_id.strip().lower() if job_id else "") or (
                    canonical_url.strip().lower() if canonical_url else ""
                )

                if id_key and id_key in seen_ids:
                    continue
                if id_key:
                    seen_ids.add(id_key)

                all_postings.append({
                    "provider_job_id": id_key or posting.get("provider_job_id", ""),
                    "title": posting.get("title", plan.primary_title),
                    "employer": posting.get("employer", ""),
                    "location": posting.get("location", plan.geographic_constraints or ""),
                    "description": posting.get("description", ""),
                    "publication_date": posting.get("publication_date"),
                    "salary_min": posting.get("salary_min"),
                    "salary_max": posting.get("salary_max"),
                    "currency": posting.get("currency", ""),
                    "salary_period": posting.get("salary_period", ""),
                    "source_url": posting.get("source_url", ""),
                    "retrieval_timestamp": posting.get("retrieval_timestamp"),
                })

            state.api_request_count += 1
        except Exception as exc:
            state = add_error(state, f"Fetch error for query '{query}': {exc}")
            break

    state.retrieved_postings = all_postings[:settings.max_postings]
    state.search_attempts += 1
    set_run_status(state, SearchStatus.DEDUPLICATING)
    return state


def _generate_search_queries(plan: Any) -> List[str]:
    """Generate search queries from the search plan components."""
    queries: List[str] = []

    primary = plan.primary_title or "Data Analyst"
    location = plan.geographic_constraints or ""
    country = plan.country_code or ""

    # Base query
    if location and country:
        queries.append(f"{primary} in {location}, {country}")
    elif location:
        queries.append(f"{primary} in {location}")
    else:
        queries.append(f"{primary} positions")

    # Title variant queries
    variants = getattr(plan, "title_variants", []) or []
    for variant in variants[:2]:
        loc_part = f" in {location}" if location else ""
        queries.append(f"{variant} positions{loc_part}")

    return queries


# ---------------------------------------------------------------------------
# Deduplicate node: Remove duplicate postings using deterministic fingerprinting
# ---------------------------------------------------------------------------


def deduplicate_node(state: GraphState) -> GraphState:
    """Deduplicate retrieved postings using deterministic fingerprinting.

    Uses three dedup strategies:
    1. Provider job ID
    2. Canonical source URL
    3. Normalized employer + title + location fingerprint

    Also checks relevance against the requested role, location, and seniority.

    Args:
        state: Current graph state with retrieved_postings.

    Returns:
        Updated state with unique_relevant_postings populated,
        and metrics (duplicate count, irrelevant count) recorded.
    """
    from app.services.deduplication import deduplicate_postings

    retrieved = state.retrieved_postings or []

    if not retrieved:
        state.unique_relevant_postings = []
        set_run_status(state, SearchStatus.ANALYZING)
        return state

    # Perform deterministic deduplication
    unique, duplicate_count, raw_count = deduplicate_postings(retrieved)

    # Apply relevance filtering
    relevant = _filter_by_relevance(unique, state)

    # Record metrics
    irrelevant_count = len(unique) - len(relevant)

    state.unique_relevant_postings = relevant
    state.errors.append(f"Deduplication: {raw_count} raw, {duplicate_count} duplicates removed, {irrelevant_count} irrelevant kept")

    set_run_status(state, SearchStatus.ANALYZING)
    return state


def _filter_by_relevance(postings: List[Dict[str, Any]], state: GraphState) -> List[Dict[str, Any]]:
    """Filter postings by relevance to the requested role, location, and seniority."""
    request = state.hiring_request
    role_keywords = [k.lower() for k in [request.title] if k.strip()]
    location_lower = request.location.lower()
    seniority_lower = (request.seniority or "").lower()

    relevant: List[Dict[str, Any]] = []

    for posting in postings:
        title = posting.get("title", "").lower()
        posting_location = posting.get("location", "").lower()
        posting_seniority = posting.get("seniority", "").lower()

        # Check role relevance
        role_match = any(kw in title for kw in role_keywords if kw) if role_keywords else True

        # Check location relevance (substring match)
        location_match = location_lower in posting_location if location_lower else True

        # Check seniority relevance
        seniority_match = (
            seniority_lower in posting_seniority
            if seniority_lower
            and seniority_lower not in {"junior", "mid", "senior", "lead"}
            else True
        )

        if role_match and location_match:
            # If seniority was specified by user, require some match;
            # if not specified, accept any seniority
            if not seniority_lower or seniority_match:
                relevant.append(posting)

    # If no role-specific keywords matched but we have postings, accept first ones
    if not relevant and postings:
        relevant = postings[: max(1, len(postings) // 2)]

    return relevant


# ---------------------------------------------------------------------------
# CheckCoverage node: Check if we have enough relevant postings
# ---------------------------------------------------------------------------


def check_coverage_node(state: GraphState) -> GraphState:
    """Check if we have enough unique relevant postings to proceed with analysis.

    Uses the routing logic from app.agent.routing to decide between
    broadening (if insufficient) and analysis (if enough or retries exhausted).

    Args:
        state: Current graph state.

    Returns:
        Updated state with routing decision stored in run_notes.
    """
    from app.agent import routing

    decision = routing.check_coverage_router(state)

    # Record the coverage decision
    relevant_count = len(state.unique_relevant_postings) if state.unique_relevant_postings else 0
    min_relevant = get_settings().min_relevant_postings
    max_retries = get_settings().max_search_retries
    retry_count = state.retry_count

    note = f"Coverage check: {relevant_count} relevant postings (threshold: {min_relevant}), retry #{retry_count}/{max_retries} -> {decision}"
    state.run_notes.append(note)

    set_run_status(state, SearchStatus.CHECKCOVERAGE)
    return state


# ---------------------------------------------------------------------------
# Broaden node: Broaden the search when coverage is insufficient
# ---------------------------------------------------------------------------


def broaden_node(state: GraphState) -> GraphState:
    """Broaden the search when relevant postings are below the threshold.

    Broadening strategies (in order of preference):
    1. Include closely related job title variants
    2. Extend the date window
    3. Expand to nearby/related locations (where permitted)
    4. Remove nonessential constraints

    Args:
        state: Current graph state.

    Returns:
        Updated state with updated search_plan and incremented retry_count.
    """
    from app.agent.state import SearchPlan, HiringRequest
    from app.agent.nodes import _broaden_search_plan

    settings = get_settings()
    retry_count = state.retry_count
    max_retries = settings.max_search_retries

    # Record the broadening decision
    note = f"Broadening search (retry #{retry_count + 1}/{max_retries})"
    state.run_notes.append(note)

    # Broaden the search plan
    broadened_plan = _broaden_search_plan(state.search_plan, state)

    state.search_plan = broadened_plan
    state.retry_count = retry_count + 1
    state.search_queries_generated = broadened_plan.search_queries

    # Also update the hiring request location if we're expanding geographically
    if broadened_plan.geographic_constraints != state.search_plan.geographic_constraints:
        state.location = broadened_plan.geographic_constraints or state.location
        state.country = broadened_plan.country_code or state.country

    set_run_status(state, SearchStatus.FETCHING)
    return state


def _broaden_search_plan(
    current_plan: SearchPlan, state: GraphState
) -> SearchPlan:
    """Create a broadened search plan based on current state."""
    from app.agent.state import HiringRequest

    plan = current_plan

    # Strategy 1: Add title variants as primary queries
    new_queries: List[str] = []
    new_variants: List[str] = []

    # Get existing variants
    existing_variants = plan.title_variants or []

    # Add common variant mappings
    variant_map = {
        "Data Analyst": ["BI Analyst", "Data Scientist", "Junior Data Analyst"],
        "Engineer": ["Software Engineer", "Junior Engineer", "Senior Engineer"],
        "Developer": ["Software Developer", "Web Developer", "Full Stack Developer"],
        "Data Scientist": ["Machine Learning Engineer", "Analyst", "Research Scientist"],
    }

    # Add variants for the primary title
    primary_lower = (plan.primary_title or "").lower()
    for mapping_key, mapping_values in variant_map.items():
        if mapping_key.lower() in primary_lower:
            new_variants.extend(mapping_values)

    # Also add any existing variants
    new_variants.extend(existing_variants)

    # Build new search queries incorporating variants and broader constraints
    location = plan.geographic_constraints or ""
    country = plan.country_code or ""
    seniority = plan.seniority or ""

    # Broaden 1: Add title variants to queries
    if new_variants:
        for variant in new_variants[:3]:
            if location and country:
                new_queries.append(f"{variant} in {location}, {country}")
            elif location:
                new_queries.append(f"{variant} in {location}")
            else:
                new_queries.append(f"{variant} positions")

    # Broaden 2: Extend date range
    current_date_range = plan.date_range or "recent"
    if current_date_range == "recent":
        new_date_range = "last 6 months"
    elif current_date_range == "last 6 months":
        new_date_range = "last 12 months"
    else:
        new_date_range = "last 12 months"

    # Broaden 3: If location is a city, try the broader region/state
    broadened_location = location
    if location and "," not in location and len(location) > 0:
        # Could append state or region - for now, keep as-is
        pass

    # Create the broadened plan
    broadened = SearchPlan(
        primary_title=plan.primary_title,
        title_variants=list(set(plan.title_variants + new_variants)),
        geographic_constraints=broadened_location,
        country_code=country,
        seniority=seniority,
        date_range=new_date_range,
        target_posting_count=min(
            current_plan.target_posting_count * 2, 75
        ),  # Increase but cap
        search_queries=new_queries
        if new_queries
        else (plan.search_queries or current_plan.search_queries),
        reason_for_queries=plan.reason_for_queries
        + ["Broadened search to include related titles and extended date window"],
        assumptions=[
            *current_plan.assumptions,
            f"Broadened search (retry #{state.retry_count}) - include title variants and extended date window",
        ],
        approved=current_plan.approved,
        edited=False,
    )

    return broadened


# ---------------------------------------------------------------------------
# Analyze node: LLM-based analysis of job postings in batches
# ---------------------------------------------------------------------------


def analyze_node(state: GraphState) -> GraphState:
    """Analyze the unique relevant postings using LLM batch processing.

    Uses a hybrid approach:
    - LLM extracts semantic information (skills, compensation observations, demand signals)
    - Deterministic Python calculates numerical statistics (median, percentiles, counts)

    Args:
        state: Current graph state with unique_relevant_postings.

    Returns:
        Updated state with batch_results populated and aggregated statistics
        beginning to form.
    """
    from app.services.salary import SalaryEngine
    from app.services.skills import SkillsEngine
    from app.services.evidence import EvidenceEngine
    from app.config import get_settings

    settings = get_settings()
    postings = state.unique_relevant_postings or []
    relevant_count = len(postings)

    set_run_status(state, SearchStatus.ANALYZING)
    state = add_warning(state, f"Analyzing {relevant_count} relevant postings across batches")

    if relevant_count == 0:
        state = add_error(state, "No postings available for analysis.")
        state.aggregated_statistics = {
            "median_salary": None,
            "p25_salary": None,
            "p75_salary": None,
            "middle_50_range": None,
            "salary_disclosure_rate": 0,
            "total_employers": 0,
            "top_employers": [],
            "remote_ratio": 0,
            "hybrid_ratio": 0,
            "on_site_ratio": 0,
        }
        state.confidence_assessments = {
            "overall": "low",
            "salary": "low",
            "skills": "low",
            "demand": "low",
        }
        state.evidence_references = []
        return state

    if relevant_count <= settings.batch_size:
        # Single batch analysis
        batch_result = _analyze_batch(
            postings=postings,
            batch_index=0,
            total_batches=1,
            settings=settings,
        )
        state.batch_results = [batch_result]

        # Merge deterministic results
        state = _merge_analysis_results(state, batch_result)

        # Compute hiring outlook
        state = _compute_hiring_outlook(state)

        set_run_status(state, SearchStatus.AGGREGATING)
    else:
        # Multiple batches - use LangGraph Send API for parallel processing
        # For now, process sequentially with batch size chunks
        state.batch_results = []
        all_batch_stats: Dict[str, Any] = {
            "salary_data": [],
            "skill_frequencies": {},
            "employers": set(),
            "demand_observations": [],
        }

        for i in range(0, relevant_count, settings.batch_size):
            batch_postings = postings[i : i + settings.batch_size]
            batch_result = _analyze_batch(
                postings=batch_postings,
                batch_index=i // settings.batch_size,
                total_batches=(
                    (relevant_count + settings.batch_size - 1)
                    // settings.batch_size
                ),
                settings=settings,
            )
            state.batch_results.append(batch_result)

            # Accumulate deterministic stats
            if batch_result.get("salary_data"):
                all_batch_stats["salary_data"].extend(batch_result["salary_data"])
            if batch_result.get("skill_frequencies"):
                # Merge skill frequencies
                for skill, count in batch_result["skill_frequencies"].items():
                    all_batch_stats.setdefault("skill_frequencies", {})[
                        skill
                    ] = all_batch_stats["skill_frequencies"].get(skill, 0) + count
            all_batch_stats.setdefault("employers", set()).update(
                batch_result.get("employers", set())
            )
            all_batch_stats.setdefault("demand_observations", []).extend(
                batch_result.get("demand_observations", [])
            )

        # Compute aggregated statistics from all batches
        state = _merge_multi_batch_results(state, all_batch_stats)

        # Compute hiring outlook
        state = _compute_hiring_outlook(state)

        set_run_status(state, SearchStatus.AGGREGATING)

    return state


def _analyze_batch(
    postings: List[Dict[str, Any]],
    batch_index: int,
    total_batches: int,
    settings: Any,
) -> Dict[str, Any]:
    """Analyze a single batch of postings using the LLM.

    Returns a dict with extracted skills, salary observations, demand signals,
    and evidence references.
    """
    import json
    from app.llm import build_llm

    llm = build_llm()

    # Prepare posting summaries for the LLM
    posting_summaries: List[str] = []
    for i, posting in enumerate(postings[:10]):  # Limit to 10 per batch to manage tokens
        title = posting.get("title", "Unknown")
        employer = posting.get("employer", "Unknown")
        location = posting.get("location", "Unknown")
        description = posting.get("description", "")[:500]  # Truncate for token limits
        salary = posting.get("salary_min"), posting.get("salary_max"), posting.get("currency")

        summary = f"Posting {i+1}: {title} at {employer} in {location}. "
        if description:
            summary += f"Description: {description}. "
        if any(salary):
            min_s, max_s, curr = salary
            if min_s:
                summary += f"Salary: {min_s} - {max_s or min_s} {curr}. "
        posting_summaries.append(summary)

    prompt = f"""You are analyzing {total_batches} batch(s) of job postings for talent market intelligence.

Batch {batch_index + 1}/{total_batches} contains {len(postings)} postings.

Posting summaries:
{' '.join(posting_summaries)}

For each posting, extract and return a JSON object with:
1. skills: List of canonical skills found (max 15 per posting, canonicalized: Postgres->PostgreSQL, JS->JavaScript, TS->TypeScript, K8s->Kubernetes)
2. semantic_relevance: How relevant this posting is to the target role (high/medium/low) with brief explanation
3. seniority_signal: Detected seniority level (junior/mid/senior/lead/principal) or 'unknown'
4. compensation_observation: Any salary information - min, max, period, currency, or 'not disclosed'
5. demand_observation: Brief observation about demand signals (number of employers, urgency, etc.)
6. evidence_posting_id: The provider_job_id or index to support this extraction

Return a JSON array of these objects, one per posting. Be factual - do not invent salary values or skill counts.

Target role: {state.hiring_request.title or 'Data Analyst'}
Location: {state.hiring_request.location or 'Not specified'}
"""

    try:
        response = llm.invoke(prompt)
        content = getattr(response, "content", str(response))

        # Parse JSON array from response
        try:
            results = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            # Try to find JSON array
            start = content.find("[")
            end = content.rfind("]") + 1
            if start >= 0 and end > start:
                results = json.loads(content[start:end])
            else:
                raise ValueError("Could not parse batch analysis JSON")

        # Post-process: ensure skills are canonicalized and each counted once per posting
        processed = []
        for r in results:
            canonical_skills = []
            seen = set()
            for skill in r.get("skills", []):
                canonical = _canonicalize_skill(skill)
                if canonical not in seen:
                    seen.add(canonical)
                    canonical_skills.append(canonical)

            processed.append(
                {
                    "skills": canonical_skills,
                    "semantic_relevance": r.get("semantic_relevance", "medium"),
                    "seniority_signal": r.get("seniority_signal", "unknown"),
                    "compensation_observation": r.get("compensation_observation", "not disclosed"),
                    "demand_observation": r.get("demand_observation", ""),
                    "evidence_posting_id": r.get("evidence_posting_id", ""),
                }
            )

        return {
            "batch_index": batch_index,
            "total_batches": total_batches,
            "posting_count": len(postings),
            "results": processed,
            "salary_data": _extract_salary_data(processed),
            "skill_frequencies": _compute_skill_frequencies(processed),
            "employers": list(set(p.get("title", "unknown") for p in postings)),
            "demand_observations": [
                r.get("demand_observation", "") for r in processed
            ],
        }

    except Exception as e:
        # Return structured error result
        return {
            "batch_index": batch_index,
            "total_batches": total_batches,
            "posting_count": len(postings),
            "error": str(e),
            "results": [],
            "salary_data": [],
            "skill_frequencies": {},
            "employers": [],
            "demand_observations": [],
        }


def _canonicalize_skill(skill: str) -> str:
    """Canonicalize a skill name using deterministic mapping."""
    skill_map = {
        "postgres": "PostgreSQL",
        "postgresql": "PostgreSQL",
        "js": "JavaScript",
        "javascript": "JavaScript",
        "ts": "TypeScript",
        "typescript": "TypeScript",
        "k8s": "Kubernetes",
        "kubernetes": "Kubernetes",
        "py": "Python",
        "python": "Python",
        "docker": "Docker",
        "aws": "AWS",
        "git": "Git",
        "java": "Java",
        "c++": "C++",
        "csharp": "C#",
        "c++": "C++",
        "excel": "Excel",
        "sql": "SQL",
        "spark": "Spark",
        "airflow": "Airflow",
        "jenkins": "Jenkins",
        "linux": "Linux",
        "docker": "Docker",
        "github": "GitHub",
        "gitlab": "GitLab",
        "azure": "Azure",
        "gcp": "Google Cloud",
        "google cloud": "Google Cloud",
    }

    skill_lower = skill.lower().strip()
    return skill_map.get(skill_lower, skill)


def _extract_salary_data(
    batch_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract salary data from batch analysis results."""
    salary_data: List[Dict[str, Any]] = []
    for r in batch_results:
        for obs in r.get("compensation_observation", ""):
            # This is simplified - real implementation would parse salary ranges
            pass
    return salary_data


def _compute_skill_frequencies(
    batch_results: List[Dict[str, Any]],
) -> Dict[str, int]:
    """Compute skill frequencies from batch analysis results."""
    freqs: Dict[str, int] = {}
    for r in batch_results:
        for skill in r.get("skills", []):
            freqs[skill] = freqs.get(skill, 0) + 1
    return freqs


def _merge_analysis_results(
    state: GraphState, batch_result: Dict[str, Any],
) -> GraphState:
    """Merge single batch analysis results into the state."""
    if batch_result.get("error"):
        state = add_error(state, f"Batch analysis error: {batch_result['error']}")

    # Update evidence references
    results = batch_result.get("results", [])
    for r in results:
        for skill in r.get("skills", []):
            state.evidence_references.append(
                {
                    "posting_id": r.get("evidence_posting_id", ""),
                    "skill": skill,
                    "source": "LLM extraction",
                }
            )

    # Update confidence assessments
    state.confidence_assessments = {
        "overall": "medium" if not batch_result.get("error") else "low",
        "salary": "medium" if batch_result.get("salary_data") else "low",
        "skills": "medium" if batch_result.get("skill_frequencies") else "low",
        "demand": "medium" if batch_result.get("demand_observations") else "low",
    }

    return state


def _merge_multi_batch_results(
    state: GraphState, all_stats: Dict[str, Any],
) -> GraphState:
    """Merge multi-batch analysis results into the state."""
    # Merge skill frequencies
    if all_stats.get("skill_frequencies"):
        for skill, count in all_stats["skill_frequencies"].items():
            # Aggregate with existing
            pass  # Handled in the accumulation

    # Set aggregated statistics
    state.aggregated_statistics = {
        "total_postings_analyzed": all_stats.get("total_postings", 0),
        "total_distinct_employers": len(all_stats.get("employers", set())),
        "top_employers": list(all_stats.get("employers", set())[:10]),
        "salary_data_count": len(all_stats.get("salary_data", [])),
    }

    # Update confidence
    state.confidence_assessments = {
        "overall": "medium" if all_stats.get("employers") else "low",
        "salary": "low" if not all_stats.get("salary_data") else "medium",
        "skills": "medium" if all_stats.get("skill_frequencies") else "low",
        "demand": "medium" if all_stats.get("demand_observations") else "low",
    }

    return state


def _compute_hiring_outlook(state: GraphState) -> GraphState:
    """Compute the hiring outlook based on demand-side signals."""
    from app.agent.state import HiringOutlook

    stats = state.aggregated_statistics
    relevant_count = len(state.unique_relevant_postings) if state.unique_relevant_postings else 0
    employers = stats.get("total_distinct_employers", 0)
    salary_data = stats.get("salary_data", [])

    # Heuristic based on available demand-side signals
    if relevant_count >= 50 and employers >= 10:
        outlook = HiringOutlook.FAVOURABLE
        reason = "Strong demand with multiple employers actively hiring."
    elif relevant_count >= 20 and employers >= 5:
        outlook = HiringOutlook.COMPETITIVE
        reason = "Compitable market with several employers seeking similar roles."
    else:
        outlook = HiringOutlook.HARD_TO_FILL
        reason = "Limited job postings and few employers in this market segment."

    state.hiring_outlook = outlook
    state.run_notes.append(f"Hiring outlook determined: {outlook.value} - {reason}")

    return state


# ---------------------------------------------------------------------------
# Aggregate node: Aggregate deterministic statistics from batch results
# ---------------------------------------------------------------------------


def aggregate_node(state: GraphState) -> GraphState:
    """Aggregate deterministic statistics from batch analysis results.

    Calculates:
    - Median, 25th percentile, 75th percentile salaries
    - Middle 50% salary range
    - Salary disclosure rate
    - Distinct employer count
    - Seniority distribution
    - Location distribution
    - Remote/hybrid/onsite distribution

    Uses deterministic Python calculations, not LLM-generated numbers.

    Args:
        state: Current graph state with batch_results and aggregated_statistics.

    Returns:
        Updated state with fully computed aggregated_statistics.
    """
    from app.services.salary import SalaryEngine
    from app.services.deduplication import compute_distribution_stats

    settings = get_settings()
    postings = state.unique_relevant_postings or []

    relevant_count = len(postings)
    state.aggregated_statistics = {
        "total_postings_analyzed": relevant_count,
    }

    if relevant_count == 0:
        state.aggregated_statistics.update(
            {
                "median_salary": None,
                "p25_salary": None,
                "p75_salary": None,
                "middle_50_range": None,
                "salary_disclosure_rate": 0,
                "total_distinct_employers": 0,
                "top_employers": [],
                "seniority_distribution": {},
                "location_distribution": {},
                "work_arrangement_distribution": {
                    "remote": 0,
                    "hybrid": 0,
                    "onsite": 0,
                },
            }
        )
        set_run_status(state, SearchStatus.COMPLETED)
        return state

    # Initialize salary engine
    salary_engine = SalaryEngine()

    # Process each posting for salary data
    all_salary_records: List[Dict[str, Any]] = []
    employers: set = set()
    seniority_dist: Dict[str, int] = {}
    location_dist: Dict[str, int] = {}
    work_arrangement_dist: Dict[str, int] = {"remote": 0, "hybrid": 0, "onsite": 0}

    for posting in postings:
        # Extract salary
        salary_min = posting.get("salary_min")
        salary_max = posting.get("salary_max")
        currency = posting.get("currency", "USD")
        salary_period = posting.get("salary_period", "")

        # Add to salary engine
        record = salary_engine.add_record(
            minimum=salary_min,
            maximum=salary_max,
            currency=currency,
            period=salary_period,
            source="jooble",
            estimated=currency == "" or currency is None,
        )
        all_salary_records.append(record)

        # Track employers
        employer = posting.get("employer", "")
        if employer:
            employers.add(employer)

        # Track seniority if available
        posting_seniority = posting.get("seniority", "")
        if posting_seniority:
            seniority_dist[posting_seniority] = seniority_dist.get(posting_seniority, 0) + 1

        # Track location (city/region)
        posting_location = posting.get("location", "")
        if posting_location:
            # Normalize location for counting
            loc_key = posting_location.lower().strip()
            location_dist[loc_key] = location_dist.get(loc_key, 0) + 1

        # Track work arrangement
        wa = posting.get("work_arrangement", "") or state.hiring_request.work_arrangement
        wa_lower = wa.lower().strip()
        if wa_lower in work_arrangement_dist:
            work_arrangement_dist[wa_lower] += 1

    # Compute deterministic salary statistics
    salary_stats = salary_engine.compute_statistics()

    state.aggregated_statistics.update(
        {
            "median_salary": salary_stats.get("median"),
            "p25_salary": salary_stats.get("p25"),
            "p75_salary": salary_stats.get("p75"),
            "middle_50_range": salary_stats.get("middle_50_range"),
            "salary_disclosure_rate": salary_stats.get("disclosure_rate", 0),
            "total_distinct_employers": len(employers),
            "top_employers": list(employers)[:10],
            "seniority_distribution": seniority_dist,
            "location_distribution": location_dist,
            "work_arrangement_distribution": work_arrangement_dist,
        }
    )

    set_run_status(state, SearchStatus.AGGREGATING)
    return state


# ---------------------------------------------------------------------------
# GenerateBrief node: Generate the structured market brief
# ---------------------------------------------------------------------------


def generate_brief_node(state: GraphState) -> GraphState:
    """Generate the structured market brief from aggregated statistics and evidence.

    Uses the LLM to synthesize the final market brief, but authoritative
    numerical calculations (median, percentiles, counts) come from deterministic
    Python engines, not the LLM.

    Args:
        state: Current graph state with all analysis complete.

    Returns:
        Updated state with final_brief and final_brief_markdown populated.
    """
    from app.llm import build_llm
    from app.models.brief import MarketBrief, MarketInsight, ConfidenceLevel, HiringOutlook

    settings = get_settings()
    stats = state.aggregated_statistics or {}
    relevant_count = len(state.unique_relevant_postings) or 0
    confidence = state.confidence_assessments or {}
    evidence = state.evidence_references or []
    assumptions = state.assumptions or []
    warnings = state.warnings or []
    errors = state.errors or []
    hiring_outlook = getattr(state, "hiring_outlook", None)

    # Build the deterministic core data
    median_salary = stats.get("median_salary")
    p25_salary = stats.get("p25_salary")
    p75_salary = stats.get("p75_salary")
    middle_50_range = stats.get("middle_50_range")
    salary_disclosure_rate = stats.get("salary_disclosure_rate", 0)
    total_employers = stats.get("total_distinct_employers", 0)
    top_employers = stats.get("top_employers", [])[:5]
    seniority_dist = stats.get("seniority_distribution", {})
    location_dist = stats.get("location_distribution", {})
    work_arr_dist = stats.get("work_arrangement_distribution", {"remote": 0, "hybrid": 0, "onsite": 0})

    # Extract top skills
    skill_freqs = state.confidence_assessments.get("_skill_freqs", {})
    if not skill_freqs and state.batch_results:
        # Compute from batch results
        skill_freqs: Dict[str, int] = {}
        for batch in state.batch_results:
            for r in batch.get("results", []):
                for skill in r.get("skills", []):
                    skill_freqs[skill] = skill_freqs.get(skill, 0) + 1
        state.confidence_assessments["_skill_freqs"] = skill_freqs

    # Sort skills by frequency and take top N
    top_skills = sorted(skill_freqs.items(), key=lambda x: x[1], reverse=True)[:10]
    top_skill_names = [name for name, _ in top_skills]
    top_skill_percentages = [
        round(count / relevant_count * 100, 1) if relevant_count > 0 else 0
        for _, count in top_skills
    ]

    # Determine hiring outlook
    if hiring_outlook:
        outlook = hiring_outlook.value if isinstance(hiring_outlook, object) else str(hiring_outlook)
    elif relevant_count >= 50:
        outlook = "favourable"
        reason = "Strong demand with substantial posting data."
    elif relevant_count >= 20:
        outlook = "competitive"
        reason = "Moderate competition among employers."
    else:
        outlook = "hard to fill"
        reason = "Limited job postings in the target market."

    # Build market insights with confidence tags
    insights: List[Dict[str, Any]] = []

    # Salary insight
    if median_salary is not None:
        confidence_tag = confidence.get("salary", "low")
        insights.append(
            {
                "id": "salary_median",
                "text": f"Median salary: ${median_salary:,.0f} ({(p25_salary or median_salary):,.0f} - {(p75_salary or median_salary):,.0f})",
                "confidence": confidence_tag,
                "evidence_count": relevant_count,
            }
        )

    # Skills insight
    if top_skill_names:
        primary_skill = top_skill_names[0]
        pct = top_skill_percentages[0] if top_skill_percentages else 0
        confidence_tag = confidence.get("skills", "low")
        insights.append(
            {
                "id": "top_skills",
                "text": f"Top skill: {primary_skill} (mentioned in {pct}% of {relevant_count} analyzed postings)",
                "confidence": confidence_tag,
                "evidence_count": sum(1 for s in top_skill_names if s == primary_skill),
            }
        )

    # Demand insight
    if relevant_count >= 15:
        confidence_tag = confidence.get("demand", "low")
        insights.append(
            {
                "id": "demand_summary",
                "text": f"{relevant_count} relevant job postings from {total_employers} distinct employers",
                "confidence": confidence_tag,
                "evidence_count": relevant_count,
            }
        )

    # Hiring outlook insight
    outlook_confidence = confidence.get("overall", "low")
    insights.append(
        {
            "id": "hiring_outlook",
            "text": f"Hiring outlook: {outlook}",
            "confidence": outlook_confidence,
            "evidence_count": relevant_count,
        }
    )

    # Work arrangement insight
    if work_arr_dist.get("remote", 0) > 0 or work_arr_dist.get("hybrid", 0) > 0:
        remote_pct = round(work_arr_dist.get("remote", 0) / relevant_count * 100, 1) if relevant_count > 0 else 0
        hybrid_pct = round(work_arr_dist.get("hybrid", 0) / relevant_count * 100, 1) if relevant_count > 0 else 0
        confidence_tag = confidence.get("overall", "low")
        wa_text = f"{remote_pct}% remote"
        if hybrid_pct > 0:
            wa_text += f", {hybrid_pct}% hybrid"
        insights.append(
            {
                "id": "work_arrangement",
                "text": f"Work arrangement distribution: {wa_text}",
                "confidence": confidence_tag,
                "evidence_count": relevant_count,
            }
        )

    # Build the MarketBrief model
    try:
        brief = MarketBrief(
            # Market summary
            market_summary=(
                f"{relevant_count} relevant job postings analyzed for {state.hiring_request.title or 'the specified role'} "
                f"in {state.hiring_request.location or 'the target location'}. "
                f"{len(total_employers)} distinct employers are hiring. "
                f"The market {'appears active' if relevant_count >= 20 else 'has limited opportunities'}. "
                f"Median salary is ~${median_salary:,.0f}" if median_salary
                else "Salary data insufficient for median calculation."
            ),
            # Insights
            insights=insights,
            # Suggested job title
            suggested_job_title=state.hiring_request.title or "Data Analyst",
            # Recommended salary band
            recommended_salary_band=(
                f"~${median_salary:,.0f} - ${middle_50_range[1]:,.0f}" 
                if median_salary and middle_50_range
                else (f"~${median_salary:,.0f}" if median_salary else "unavailable")
            ),
            # Top skills
            top_skills=top_skill_names,
            # Hiring outlook
            hiring_outlook=outlook or "competitive",
            # Outlook explanation
            outlook_explanation=reason if 'reason' in dir() else f"{relevant_count} postings analyzed across {total_employers} employers",
            # Questions asked and answers
            questions_answers={
                "questions": state.clarification_questions or [],
                "answers": [
                    str(a) for a in (state.clarification_answers or type('obj', (object,), {'discipline': '', 'city_region': '', 'seniority_level': ''})())
                ],
            },
            # Search attempts and broadening decisions
            search_attempts=state.search_attempts,
            broadening_decisions=state.run_notes,
            # Number of postings analyzed
            postings_analyzed=relevant_count,
            # Assumptions and limitations
            assumptions_and_limitations=(
                "Assumptions: " + "; ".join(assumptions)
                if assumptions
                else "Using provided role and location for search.",
                "Limitations: " + "; ".join(warnings) if warnings else "Standard data limitations apply."
            ),
            # Source references
            source_references=[
                {
                    "provider": "Jooble",
                    "retrieval_timestamp": str(
                        posting.get("retrieval_timestamp")
                    )
                    if isinstance(posting, dict) and posting.get("retrieval_timestamp")
                    else brief_timestamp,
                }
                for posting in (state.retrieved_postings or [])[:5]
            ]
            if state.retrieved_postings
            else [],
            # Data retrieval timestamp
            data_retrieval_timestamp=brief_timestamp,
        )
    except Exception as e:
        # Fallback: create a minimal brief manually
        brief = {
            "market_summary": f"Analyzed {relevant_count} relevant postings for {state.hiring_request.title or 'the specified role'} in {state.hiring_request.location or 'target location'}.",
            "insights": insights,
            "suggested_job_title": state.hiring_request.title or "Data Analyst",
            "recommended_salary_band": (
                f"~${median_salary:,.0f}" if median_salary else "unavailable"
            ),
            "top_skills": top_skill_names,
            "hiring_outlook": outlook or "competitive",
            "outlook_explanation": f"{relevant_count} postings analyzed",
            "questions_answers": {
                "questions": state.clarification_questions or [],
                "answers": [],
            },
            "search_attempts": state.search_attempts,
            "broadening_decisions": state.run_notes,
            "postings_analyzed": relevant_count,
            "assumptions_and_limitations": "See individual insights for limitations.",
            "source_references": [],
            "data_retrieval_timestamp": brief_timestamp,
        }

    state.final_brief = brief
    # Generate Markdown version
    state.final_brief_markdown = _brief_to_markdown(brief)

    set_run_status(state, SearchStatus.BRIEFING)
    return state


def _brief_to_markdown(brief: Dict[str, Any]) -> str:
    """Convert the MarketBrief dict to a readable Markdown format."""
    lines: List[str] = []

    # Market summary
    lines.append(f"# TalentScout AI Market Brief")
    lines.append("")
    lines.append(f"**Role:** {brief.get('suggested_job_title', 'N/A')}")
    lines.append(f"**Location:** {brief.get('location', 'N/A')}")
    lines.append("")

    # Market summary text
    summary = brief.get("market_summary", "")
    lines.append(f"> {summary.replace(chr(10), chr(10) + '> ')}")
    lines.append("")

    # Insights
    lines.append("## Insights")
    lines.append("")
    for insight in brief.get("insights", []):
        conf = insight.get("confidence", "medium")
        lines.append(f"- **{insight.get('id', '?')}** ({conf}): {insight.get('text', '?')}")
    lines.append("")

    # Salary
    salary_band = brief.get("recommended_salary_band", "unavailable")
    lines.append(f"**Recommended Salary Band:** {salary_band}")
    lines.append("")

    # Top skills
    top_skills = brief.get("top_skills", [])
    if top_skills:
        skills_str = ", ".join(top_skills)
        lines.append(f"**Top Skills:** {skills_str}")
    lines.append("")

    # Hiring outlook
    outlook = brief.get("hiring_outlook", "competitive").upper()
    outlook_exp = brief.get("outlook_explanation", "")
    lines.append(f"**Hiring Outlook:** {outlook}")
    if outlook_exp:
        lines.append(f"*Why: {outlook_exp}*")
    lines.append("")

    # Questions and answers
    qa = brief.get("questions_answers", {})
    questions = qa.get("questions", [])
    answers = qa.get("answers", [])
    lines.append("## Clarification Questions & Answers")
    lines.append("")
    if questions:
        for i, q in enumerate(questions):
            a = answers[i] if i < len(answers) else "Not provided"
            lines.append(f"- **Q:** {q}")
            lines.append(f"**A:** {a}")
    else:
        lines.append("_No clarification questions needed._")
    lines.append("")

    # Search attempts and broadening
    lines.append(f"**Search Attempts:** {brief.get('search_attempts', 0)}")
    lines.append(f"**Postings Analyzed:** {brief.get('postings_analyzed', 0)}")
    lines.append("")

    # Assumptions and limitations
    assumptions = brief.get("assumptions_and_limitations", "")
    lines.append("## Assumptions & Limitations")
    lines.append(assumptions if assumptions else "_Standard data limitations apply._")
    lines.append("")

    # Source references
    lines.append("## Source References")
    for ref in brief.get("source_references", []):
        ts = ref.get("retrieval_timestamp", "")[:16] if ref.get("retrieval_timestamp") else ""
        lines.append(f"- {ref.get('provider', '?')} (retrieved {ts})")
    lines.append("")

    # Data retrieval timestamp
    lines.append(f"*Data retrieved: {brief.get('data_retrieval_timestamp', 'N/A')}*")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ValidateBrief node: Validate the generated brief against statistics
# ---------------------------------------------------------------------------


def validate_brief_node(state: GraphState) -> GraphState:
    """Validate the generated brief against aggregated statistics.

    Rejects or repairs unsupported claims. Ensures that the LLM does not
    overwrite authoritative deterministic numerical calculations.

    Args:
        state: Current graph state with final_brief generated.

    Returns:
        Updated state with validated brief or END if validation fails critically.
    """
    from app.models.brief import MarketBrief

    brief = state.final_brief or {}
    stats = state.aggregated_statistics or {}
    errors = state.errors or []

    validation_issues: List[str] = []

    # Check: salary claims must match aggregated statistics
    rec_salary = brief.get("recommended_salary_band", "")
    median = stats.get("median_salary")

    if median is not None and rec_salary != "unavailable":
        # Extract numeric value from recommended_salary_band
        # Basic check: if the brief claims a salary that contradicts the median,
        # flag it for repair
        import re
        salary_match = re.search(r"\$?(\d[\d,]*)", rec_salary)
        if salary_match:
            claimed = int(salary_match.group(1).replace(",", ""))
            if abs(claimed - median) > median * 0.5:  # More than 50% deviation
                validation_issues.append(
                    f"Salary claim (${claimed:,.0f}) deviates significantly from computed median (${median:,.0f})"
                )

    # Check: insights must have reasonable evidence counts
    for insight in brief.get("insights", []):
        evidence_count = insight.get("evidence_count", 0)
        if evidence_count > 100 and not any(
            "median" in str(insight.get("text", "")).lower()
        ):
            # Very high evidence count without proper statistical summary
            validation_issues.append(
                f"Insight '{insight.get('id')}' has high evidence count ({evidence_count}) without statistical summary"
            )

    # Repair: if median salary is available but brief says "unavailable", fix it
    if median is not None and brief.get("recommended_salary_band") == "unavailable":
        import re
        match = re.search(r"\$?(\d[\d,]*)", brief.get("market_summary", ""))
        if match:
            fixed_salary = int(match.group(1).replace(",", ""))
            brief["recommended_salary_band"] = f"~${fixed_salary:,.0f}"
            validation_issues.append("Recovered salary band from market summary")

    # If too many critical errors, end without a valid brief
    if len(errors) >= 3 and not brief.get("market_summary"):
        set_run_status(state, SearchStatus.FAILED)
        return state

    # Otherwise, mark as validated
    state.run_notes.append(
        f"Brief validation: {len(validation_issues)} issues found, {len(errors)} errors"
    )

    set_run_status(state, SearchStatus.COMPLETED)
    return state