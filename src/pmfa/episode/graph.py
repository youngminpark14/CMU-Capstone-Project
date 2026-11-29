"""The episode graph: one LangGraph ``StateGraph`` that every run mode shares."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from pmfa.ports import World
from pmfa.state.client import StateClient

from .pipeline import EpisodeState, Pipeline
from .trace import Tracer

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

END = "end"

EDGES: dict[str, tuple[str, ...]] = {
    "trigger": ("match",),
    "match": ("research", "record"),
    "research": ("forecast_start", "record"),
    "forecast_start": ("forecast_step", "record"),
    "forecast_step": ("forecast_step", "forecast_finish", "record"),
    "forecast_finish": ("size", "match", "record"),
    "size": ("gate", "record"),
    "gate": ("route", "execute", "record"),
    "route": ("execute", "pause", "record"),
    "pause": ("review",),
    "review": ("gate", "record"),
    "execute": ("size", "hold", "record"),
    "hold": ("reconcile",),
    "reconcile": ("hold", "record"),
    "record": (END,),
}
"""Where each node can go next."""

RECURSION_LIMIT = 200
"""Steps one graph invocation may take."""


def _next(state: EpisodeState) -> str:
    return state["goto"]


def _wire(nodes: Mapping[str, Callable[[EpisodeState], dict[str, Any]]]) -> Any:
    from langgraph.graph import END as LG_END
    from langgraph.graph import START, StateGraph

    builder = StateGraph(EpisodeState)
    for name in EDGES:
        builder.add_node(name, nodes[name])
    builder.add_edge(START, "trigger")
    for name, targets in EDGES.items():
        mapped = {t: (LG_END if t == END else t) for t in targets}
        if len(targets) == 1:
            builder.add_edge(name, next(iter(mapped.values())))
        else:
            builder.add_conditional_edges(name, _next, mapped)
    return builder


def build_graph(
    world: World,
    *,
    client: StateClient,
    checkpointer: BaseCheckpointSaver[Any],
    tracer: Tracer | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The compiled episode graph over ``world``."""
    pipeline = Pipeline(world, client, tracer or Tracer(world.store, world.clock))
    return _wire(pipeline.nodes()).compile(checkpointer=checkpointer)


def mermaid() -> str:
    """The episode graph as Mermaid text."""

    def placeholder(state: EpisodeState) -> dict[str, Any]:  # pragma: no cover - never run
        raise AssertionError("the Mermaid graph is drawn, not run")

    return _wire(dict.fromkeys(EDGES, placeholder)).compile().get_graph().draw_mermaid()


__all__ = ["EDGES", "build_graph", "mermaid"]
