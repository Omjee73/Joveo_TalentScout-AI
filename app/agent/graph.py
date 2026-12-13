"""LangGraph StateGraph compilation for TalentScout AI.

Compiles the typed state schema and all node functions into an executable
StateGraph with proper conditional edges, human-in-the-loop interrupts,
and checkpoint support.

The compiled graph follows the required flow:
START -> Intake -> AssessClarity -> (Clarify|Plan) -> Approval -> Fetch
-> Deduplicate -> CheckCoverage -> (Broaden|Analyze) -> Aggregate
-> GenerateBrief -> ValidateBrief -> END
"""

from __future__ import annotations

from typing import Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Interrupt
from langgraph.graph.state import CompiledStateGraph, StateGraph

from app.agent.state import GraphState, SearchStatus, ClarificationStatus
from app.agent.nodes import (
    intake_node,
    assess_clarity_node,
    clarify_node,
    plan_node,
    approval_node,
    fetch_node,
    deduplicate_node,
    check_coverage_node,
    broaden_node,
    analyze_node,
    aggregate_node,
    generate_brief_node,
    validate_brief_node,
)
from app.agent.routing import (
    assess_clarity_router,
    check_coverage_router,
    broaden_router,
    should_continue_briefing,
)


class TalentScoutGraph:
    """Compiled LangGraph StateGraph for TalentScout AI.

    Manages the graph lifecycle: compilation, execution, checkpointing,
    interrupt/resume, and session isolation.
    """

    def __init__(self, demo_mode: bool = False, llm=None):
        self.demo_mode = demo_mode
        self._checkpointer: Optional[MemoryCheckpointer] = (
            MemorySaver() if not demo_mode else None
        )
        self._graph: Optional[CompiledStateGraph] = None
        self._thread_id: Optional[str] = None

        # Track LLM instance for tool binding
        if llm is not None:
            self.llm = llm
        elif demo_mode:
            self.llm = None
        else:
            from app.llm import get_llm
            self.llm = get_llm()

        # Build the graph on initialization
        self._compile_graph()

    def _compile_graph(self) -> None:
        """Compile the LangGraph StateGraph with all nodes and edges."""

        # Create the state graph with our typed state
        graph = StateGraph(GraphState)

        # --- Add nodes ---

        # Intake: Parse raw user request
        graph.add_node("intake", intake_node)

        # AssessClarity: Determine if request is clear or ambiguous
        graph.add_node("assess_clarity", assess_clarity_node)

        # Clarify: Handle user answers to clarification questions
        graph.add_node("clarify", clarify_node)

        # Plan: Generate search plan
        graph.add_node("plan", plan_node)

        # Approval: Human-in-the-loop approval of search plan
        graph.add_node("approval", approval_node)

        # Fetch: Execute job search
        graph.add_node("fetch", fetch_node)

        # Deduplicate: Remove duplicate postings
        graph.add_node("deduplicate", deduplicate_node)

        # CheckCoverage: Check if we have enough relevant postings
        graph.add_node("check_coverage", check_coverage_node)

        # Broaden: Broaden the search when coverage is insufficient
        graph.add_node("broaden", broaden_node)

        # Analyze: LLM-based batch analysis of postings
        graph.add_node("analyze", analyze_node)

        # Aggregate: Deterministic statistics computation
        graph.add_node("aggregate", aggregate_node)

        # GenerateBrief: Generate the structured market brief
        graph.add_node("generate_brief", generate_brief_node)

        # ValidateBrief: Validate the generated brief
        graph.add_node("validate_brief", validate_brief_node)

        # --- Define edges ---

        # Entry point
        graph.set_entry_point("intake")

        # Intake -> AssessClarity
        graph.add_edge("intake", "assess_clarity")

        # AssessClarity -> Clarify (ambiguous) or Plan (clear)
        graph.add_conditional_edges(
            "assess_clarity",
            assess_clarity_router,
            {
                "clarify": "clarify",
                "plan": "plan",
            },
        )

        # Clarify -> AssessClarity (resume with user answers)
        # This is the interrupt/resume pattern
        graph.add_conditional_edges(
            "clarify",
            lambda state: "assess_clarity" if state.clarification_status == ClarificationStatus.ANSWERED
            else "END",
            # When user answers, go back to assess clarity to re-evaluate
            # In practice, the resume via Command will handle this
        )

        # Plan -> Approval (human-in-the-loop)
        graph.add_edge("plan", "approval")

        # Approval -> Fetch (if approved) or back to plan
        graph.add_conditional_edges(
            "approval",
            lambda state: "fetch" if state.approval_status == "approved"
            else "plan",  # Re-plan if rejected or edited
            {
                "fetch": "fetch",
                "plan": "plan",
            },
        )

        # Fetch -> Deduplicate
        graph.add_edge("fetch", "deduplicate")

        # Deduplicate -> CheckCoverage
        graph.add_edge("deduplicate", "check_coverage")

        # CheckCoverage -> Broaden (insufficient) or Analyze (enough/retries exhausted)
        graph.add_conditional_edges(
            "check_coverage",
            check_coverage_router,
            {
                "broaden": "broaden",
                "analyze": "analyze",
            },
        )

        # Broaden -> Fetch (if retries remain) or Analyze (if exhausted)
        graph.add_conditional_edges(
            "broaden",
            broaden_router,
            {
                "fetch": "fetch",
                "analyze": "analyze",
            },
        )

        # Analyze -> Aggregate
        graph.add_edge("analyze", "aggregate")

        # Aggregate -> GenerateBrief
        graph.add_edge("aggregate", "generate_brief")

        # GenerateBrief -> ValidateBrief
        graph.add_edge("generate_brief", "validate_brief")

        # ValidateBrief -> END (or re-run if validation fails critically)
        graph.add_conditional_edges(
            "validate_brief",
            should_continue_briefing,
            {
                "END": END,
                "validate_brief": "validate_brief",  # Re-validate if minor issues
            },
        )

        # Compile the graph with checkpointer
        if self._checkpointer:
            self._graph = graph.compile(checkpointer=self._checkpointer)
        else:
            self._graph = graph.compile()

        print(f"LangGraph compiled successfully (demo_mode={self.demo_mode})")

    def run(
        self,
        state: GraphState,
        thread_id: str,
        **kwargs,
    ) -> GraphState:
        """Execute the graph from the given state.

        Args:
            state: Initial graph state.
            thread_id: Unique thread identifier for checkpointing and session isolation.
            **kwargs: Additional keyword arguments.

        Returns:
            Final graph state after execution.
        """
        self._thread_id = thread_id
        state.thread_id = thread_id  # Attach thread ID to state

        if self._graph is None:
            raise RuntimeError("Graph not compiled. Call _compile_graph first.")

        # Execute the graph
        # Return type depends on compilation; we convert to GraphState
        result = self._graph.invoke(state, {"thread_id": thread_id})

        # Convert result back to GraphState if needed
        # The result from LangGraph invoke is a dict-like object with
        # all the state fields merged
        if isinstance(result, dict):
            # Merge into a GraphState
            final_state = GraphState(**{
                k: v for k, v in result.items()
                if k in GraphState.model_fields
            })
            return final_state

        return result

    def resume(
        self,
        state_id: str,
        user_answers: dict,
        thread_id: str | None = None,
        **kwargs,
    ) -> GraphState:
        """Resume graph execution from an interrupt point.

        Uses Command(resume=...) with the same thread ID to continue
        the graph execution after the user provides clarification answers.

        Args:
            state_id: The run ID (for identification).
            thread_id: The same thread ID used in the original execution.
            user_answers: Dict of user-provided answers to clarification questions.
            **kwargs: Additional keyword arguments.

        Returns:
            Updated graph state after resume.
        """
        # Use the provided thread ID or fallback to state ID
        self._thread_id = thread_id or state_id

        if self._graph is None:
            raise RuntimeError("Graph not compiled.")

        # Resume using Command with user answers
        # This is the key LangGraph resume mechanism
        command = Command(resume=user_answers)

        result = self._graph.invoke(
            Command(resume=user_answers),
            {"thread_id": self._thread_id},
        )

        # Convert result to GraphState
        if isinstance(result, dict):
            final_state = GraphState(**{
                k: v for k, v in result.items()
                if k in GraphState.model_fields
            })
            return final_state

        return result

    def get_graph(self) -> Optional[CompiledStateGraph]:
        """Get the compiled LangGraph instance."""
        return self._graph

    def get_thread_id(self) -> Optional[str]:
        """Get the current thread ID."""
        return self._thread_id


# Global instance (lazy initialization)
_graph_instance: Optional[TalentScoutGraph] = None


def get_graph_instance(demo_mode: bool = False) -> TalentScoutGraph:
    """Get the global Talentscout graph instance.

    Args:
        demo_mode: If True, use in-memory checkpointer for testing.

    Returns:
        The compiled TalentScoutGraph instance.
    """
    global _graph_instance

    if _graph_instance is None or _graph_instance.demo_mode != demo_mode:
        _graph_instance = TalentScoutGraph(demo_mode=demo_mode)

    return _graph_instance