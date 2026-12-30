# Copyright (c) 2026 SimpleIsHard LLC
# Canary: fada4e53-44b7-44a3-b238-20b0ccd5f989
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A call on a graph projection does not stop its worker: no step of it runs on the event loop that
serves the worker's other connections, and none holds the interpreter for as long as the graph is
large (REQ-2448, REQ-1900)."""

# Requirements: REQ-2448, REQ-1900

from __future__ import annotations

import threading

import networkx as nx
import numpy as np
import pytest

from provisa.graph_analytics import algorithms, catalog, modes, procedures
from tests.unit.test_gds_procedures import session_of, state  # noqa: F401


def _ring(nodes: int) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_nodes_from((n, {"labels": ("Person",), "properties": {}}) for n in range(nodes))
    graph.add_edges_from((n, (n + 1) % nodes, {"type": "KNOWS"}) for n in range(nodes))
    return graph


def _held() -> catalog.Projection:
    return catalog.Projection("g", _ring(4), {}, {}, {"KNOWS": "NATURAL"})


@pytest.fixture
def on_the_loop(monkeypatch) -> list[str]:
    """The steps over the whole graph that ran on the thread of the event loop."""
    loop = threading.get_ident()
    seen: list[str] = []

    def watch(module, name: str) -> None:
        step = getattr(module, name)

        def watched(*args, **kwargs):
            if threading.get_ident() == loop:
                seen.append(name)
            return step(*args, **kwargs)

        monkeypatch.setattr(module, name, watched)

    for module, name in (
        (catalog, "_packed"),
        (catalog, "_unpacked"),
        (algorithms, "subgraph"),
        (algorithms, "page_rank"),
        (procedures, "_listed"),
    ):
        watch(module, name)
    return seen


@pytest.mark.asyncio
async def test_no_step_over_the_graph_runs_on_the_event_loop(state, session_of, on_the_loop):  # noqa: F811
    with session_of("ann"):
        await catalog.add(state, _held())
        rows = await modes.page_rank_stream({"graphName": "g"}, state, "r")
        assert len(rows) == 4
        await modes.page_rank_mutate(
            {"graphName": "g", "configuration": {"mutateProperty": "rank"}}, state, "r"
        )
        held = await catalog.get(state, "g")
        assert all("rank" in p for _, p in held.graph.nodes(data="properties"))
        await catalog.mutate_relationships(state, "p", held, "NEAR", None, [(0, 2, None)])
        assert (await procedures.graph_list({}, state, "r"))[0]["relationshipCount"] == 5
        assert len(await procedures.graph_drop({"graphName": "g"}, state, "r")) == 1
    assert on_the_loop == []


def test_a_distance_search_works_in_pieces(monkeypatch):
    """scipy holds the interpreter for a whole call, so a call takes fewer rows of a larger graph."""
    graph = _ring(50)
    whole = np.concatenate(list(algorithms._distances(graph, list(graph))))
    closeness, harmonic = algorithms.closeness(graph, True), algorithms.harmonic(graph)

    monkeypatch.setattr(algorithms, "_VISITED_AT_ONCE", 1_000)
    pieces = list(algorithms._distances(graph, list(graph)))
    assert [len(piece) for piece in pieces] == [10] * 5  # 100 nodes and relationships a row
    assert np.array_equal(np.concatenate(pieces), whole)
    assert algorithms.closeness(graph, True) == pytest.approx(closeness)
    assert algorithms.harmonic(graph) == pytest.approx(harmonic)

    monkeypatch.setattr(algorithms, "_VISITED_AT_ONCE", 1)
    assert [len(piece) for piece in algorithms._distances(graph, list(graph))] == [1] * 50
