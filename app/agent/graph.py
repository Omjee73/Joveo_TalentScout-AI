"""LangGraph runtime for live hiring-market runs."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.agent.nodes import (
    aggregate_node,
    analyze_node,
    approval_node,
    assess_clarity_node,
    broaden_search_node,
    check_coverage_node,
    clarify_node,
    deduplicate_node,
    fetch_node,
    generate_brief_node,
    intake_node,
    plan_node,
    validate_brief_node,
)
from app.agent.routing import (
    route_after_approval,
    route_after_clarity,
    route_after_coverage,
    route_after_fetch,
)
from app.agent.state import GraphState


class TalentScoutGraph:
    """Compile and execute the graph with resumable, per-run checkpoints."""

    def __init__(self, demo_mode: bool = False) -> None:
        self.demo_mode = demo_mode
        self._checkpointer = MemorySaver(
            serde=JsonPlusSerializer(
                allowed_msgpack_modules=[
                    ("app.agent.state", "ClarificationStatus"),
                    ("app.agent.state", "GraphState"),
                    ("app.agent.state", "HiringOutlook"),
                    ("app.agent.state", "HiringRequest"),
                    ("app.agent.state", "SearchPlan"),
                    ("app.agent.state", "SearchStatus"),
                ]
            )
        )
        builder = StateGraph(GraphState)

        builder.add_node("intake", intake_node)
        builder.add_node("assess_clarity", assess_clarity_node)
        builder.add_node("clarify", clarify_node)
        builder.add_node("plan", plan_node)
        builder.add_node("approval", approval_node)
        builder.add_node("fetch", fetch_node)
        builder.add_node("deduplicate", deduplicate_node)
        builder.add_node("check_coverage", check_coverage_node)
        builder.add_node("broaden_search", broaden_search_node)
        builder.add_node("analyze", analyze_node)
        builder.add_node("aggregate", aggregate_node)
        builder.add_node("generate_brief", generate_brief_node)
        builder.add_node("validate_brief", validate_brief_node)

        builder.add_edge(START, "intake")
        builder.add_edge("intake", "assess_clarity")
        builder.add_conditional_edges(
            "assess_clarity",
            route_after_clarity,
            {"clarify": "clarify", "plan": "plan", "end": END},
        )
        builder.add_edge("clarify", "assess_clarity")
        builder.add_edge("plan", "approval")
        builder.add_conditional_edges(
            "approval",
            route_after_approval,
            {"fetch": "fetch", "approval": "approval", "end": END},
        )
        builder.add_conditional_edges(
            "fetch",
            route_after_fetch,
            {"deduplicate": "deduplicate", "end": END},
        )
        builder.add_edge("deduplicate", "check_coverage")
        builder.add_conditional_edges(
            "check_coverage",
            route_after_coverage,
            {"broaden": "broaden_search", "analyze": "analyze"},
        )
        builder.add_edge("broaden_search", "fetch")
        builder.add_edge("analyze", "aggregate")
        builder.add_edge("aggregate", "generate_brief")
        builder.add_edge("generate_brief", "validate_brief")
        builder.add_edge("validate_brief", END)

        self._graph: CompiledStateGraph = builder.compile(
            checkpointer=self._checkpointer
        )

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 60,
        }

    @staticmethod
    def _as_state(value: Any) -> GraphState:
        if isinstance(value, GraphState):
            return value.model_copy(deep=True)
        if not isinstance(value, dict):
            raise TypeError("LangGraph returned an unsupported state value.")
        values = {
            key: item for key, item in value.items() if key in GraphState.model_fields
        }
        return GraphState.model_validate(values)

    def run(self, state: GraphState, thread_id: str) -> GraphState:
        if not thread_id:
            raise ValueError("A non-empty run ID is required for graph checkpointing.")
        state.thread_id = thread_id
        state.run_id = state.run_id or thread_id
        self._graph.invoke(state, self._config(thread_id))
        checkpointed = self.get_state(thread_id)
        if checkpointed is None:
            raise RuntimeError("LangGraph completed without a checkpointed run state.")
        return checkpointed

    def resume(
        self,
        state_id: str,
        user_answers: dict[str, Any],
        thread_id: str | None = None,
    ) -> GraphState:
        checkpoint_id = thread_id or state_id
        if not isinstance(user_answers, dict):
            raise ValueError("Graph resume data must be a JSON object.")
        current = self.get_state(checkpoint_id)
        if current is None:
            raise KeyError("No checkpoint exists for this run.")
        if current.awaiting_input is None:
            raise ValueError("This run is not waiting for user input.")

        self._graph.invoke(
            Command(resume=user_answers),
            self._config(checkpoint_id),
        )
        checkpointed = self.get_state(checkpoint_id)
        if checkpointed is None:
            raise RuntimeError("LangGraph resume completed without a run state.")
        return checkpointed

    def get_state(self, thread_id: str) -> GraphState | None:
        snapshot = self._graph.get_state(self._config(thread_id))
        if not snapshot or not snapshot.values:
            return None
        return self._as_state(snapshot.values)

    def get_graph(self) -> CompiledStateGraph:
        return self._graph


_graph_instance: TalentScoutGraph | None = None


def get_graph_instance(demo_mode: bool = False) -> TalentScoutGraph:
    global _graph_instance
    if _graph_instance is None or _graph_instance.demo_mode != demo_mode:
        _graph_instance = TalentScoutGraph(demo_mode=demo_mode)
    return _graph_instance
