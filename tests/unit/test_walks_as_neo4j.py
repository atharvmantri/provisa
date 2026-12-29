# Copyright (c) 2026 Kenneth Stott
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Hops and walks over the model answer what Neo4j answers for the same graph (REQ-345, REQ-348):
every path of an undirected walk, a walk between two nodes the statement holds, a relationship its
start's label has none of, and a node's ``_id`` wherever the node is read."""

# Requirements: REQ-345, REQ-348, REQ-603, REQ-2136

from __future__ import annotations

import pytest

from tests.unit.ephemeral_harness import Session
from tests.unit.test_session_label_hops import _MODEL, _OWNS, _REPORTS_TO, violations

pytestmark = pytest.mark.unit


@pytest.fixture
def s(monkeypatch) -> Session:
    """Ann owns Rex and reports to Bo, who owns Mia; Cy owns Rex and reports to Ann."""
    return Session(monkeypatch, _MODEL, relationships=[_OWNS, _REPORTS_TO])


def _rows(rows) -> list[str]:
    """Each row's values, the rows in no order."""
    return sorted(repr(tuple(r.values())) for r in rows)


_ANN_MIA, _ANN_REX = ("Ann", "Mia"), ("Ann", "Rex")
_BO_MIA, _CY_REX = ("Bo", "Mia"), ("Cy", "Rex")
#: Ann-Rex, Bo-Mia and Cy-Rex by OWNS; Ann-Bo-Mia and Cy-Ann-Rex by way of a REPORTS_TO.
_REACHED = [_ANN_MIA, _ANN_REX, _BO_MIA, _CY_REX, _CY_REX]
#: And, taken either way, Ann-Cy-Rex and Bo-Ann-Rex.
_EITHER_WAY = [*_REACHED, _ANN_REX, ("Bo", "Rex")]

_WALKS = {
    "MATCH (z:Person)-[*1..2]-(g:Pet) RETURN z.name, g.name": _EITHER_WAY,
    "MATCH (g:Pet)-[*1..2]-(z:Person) RETURN z.name, g.name": _EITHER_WAY,
    "MATCH (z:Person)-[*2..2]-(g:Pet) RETURN z.name, g.name": [
        _ANN_MIA,
        _ANN_REX,
        ("Bo", "Rex"),
        _CY_REX,
    ],
    # Cy-Ann-Bo-Mia and Bo-Ann-Cy-Rex.
    "MATCH (z:Person)-[*3..3]-(g:Pet) RETURN z.name, g.name": [("Bo", "Rex"), ("Cy", "Mia")],
    "MATCH (z:Person)-[:OWNS*1..3]-(g:Pet) RETURN z.name, g.name": [_ANN_REX, _BO_MIA, _CY_REX],
    "MATCH p = (z:Person {id: 1})-[*1..2]-(g:Pet) RETURN g.name, length(p)": [
        ("Mia", 2),
        ("Rex", 1),
        ("Rex", 2),
    ],
    # Both ends held.
    "MATCH (z:Person), (g:Pet) MATCH (z)-[*1..2]->(g) RETURN z.name, g.name": _REACHED,
    "MATCH (z:Person), (g:Pet) MATCH (z)-[*1..2]-(g) RETURN z.name, g.name": _EITHER_WAY,
    "MATCH (z:Person), (g:Pet) MATCH (g)<-[*1..2]-(z) RETURN z.name, g.name": _REACHED,
    "MATCH (z:Person), (g:Pet) MATCH (g)-[*1..2]->(z) RETURN z.name, g.name": [],
    "MATCH (z:Person), (g:Pet) MATCH (z)-[:OWNS*1..2]->(g) RETURN z.name, g.name": [
        _ANN_REX,
        _BO_MIA,
        _CY_REX,
    ],
    "MATCH (z:Person), (g:Pet) MATCH (z)-[:REPORTS_TO*1..2]->(g) RETURN z.name, g.name": [],
    "MATCH (z:Person), (g:Person) MATCH (z)-[:REPORTS_TO*1..2]->(g) RETURN z.name, g.name": [
        ("Ann", "Bo"),
        ("Cy", "Ann"),
        ("Cy", "Bo"),
    ],
    "MATCH (z:Person), (g:Pet) OPTIONAL MATCH p = (z)-[*1..2]->(g) "
    "RETURN z.name, g.name, length(p)": [
        ("Ann", "Mia", 2),
        ("Ann", "Rex", 1),
        ("Bo", "Mia", 1),
        ("Bo", "Rex", None),
        ("Cy", "Mia", None),
        ("Cy", "Rex", 1),
        ("Cy", "Rex", 2),
    ],
    "MATCH (z:Person)-[:OWNS]->(g:Pet) MATCH (z)-[*1..2]->(g) RETURN z.name, g.name": [
        _ANN_REX,
        _BO_MIA,
        _CY_REX,
        _CY_REX,
    ],
    # A walk to its own start.
    "MATCH (z:Person)-[*0..3]->(z) RETURN z.name": [("Ann",), ("Bo",), ("Cy",)],
    "MATCH (z:Person)-[*1..3]->(z) RETURN z.name": [],
    # A start a WITH carries is where the walk starts.
    "MATCH (z:Person {id: 1}) WITH z MATCH (z)-[*1..2]->(g) RETURN z.name, g.name": [
        ("Ann", "Bo"),
        _ANN_MIA,
        _ANN_REX,
    ],
}

_NO_SUCH_HOP = {
    "MATCH (z:Pet)-[:REPORTS_TO]->(g:Person) RETURN z.name, g.name": [],
    "MATCH (z:Pet)-[:REPORTS_TO]->(g) RETURN z.name, g.name": [],
    "MATCH (z:Pet)-[:OWNS]->(g) RETURN z.name, g.name": [],
    "MATCH (z:Pet)-[:REPORTS_TO]->(a)-[:OWNS]->(b) RETURN z.name, b.name": [],
    "MATCH (z:Pet) WITH z MATCH (z)-[:OWNS]->(g) RETURN z.name, g.name": [],
    "MATCH (z:Pet) OPTIONAL MATCH (z)-[:REPORTS_TO]->(g:Person) RETURN z.name, g.name": [
        ("Mia", None),
        ("Rex", None),
    ],
    "MATCH (z:Pet) OPTIONAL MATCH (z)-[:REPORTS_TO]->(g) OPTIONAL MATCH (g)-[:OWNS]->(p) "
    "RETURN z.name, p.name": [("Mia", None), ("Rex", None)],
    # A condition that reads the end that is null is no hop from it.
    "MATCH (z:Pet) OPTIONAL MATCH (z)-[:OWNS]->(g) OPTIONAL MATCH (z)<-[:OWNS]-(p) "
    "WHERE g.name IS NULL RETURN z.name, p.name": [("Mia", "Bo"), ("Rex", "Ann"), ("Rex", "Cy")],
    "MATCH (z:Pet) RETURN z.name, [(z)-[:REPORTS_TO]->(g) | g.name]": [("Mia", []), ("Rex", [])],
    "MATCH (z:Pet) WHERE EXISTS { (z)-[:REPORTS_TO]->() } RETURN z.name": [],
    "MATCH (z:Pet) RETURN z.name, COUNT { (z)-[:OWNS]->() }": [("Mia", 0), ("Rex", 0)],
}

_KEYS = {
    "MATCH (z:Person)-[:OWNS]->(g) WITH g RETURN g._id": [(1,), (1,), (2,)],
    "MATCH (z:Person)-[:OWNS]->(g) WITH g AS h RETURN h._id": [(1,), (1,), (2,)],
    "MATCH (z:Person)-[:OWNS]->(g) WITH z AS h RETURN h._id": [(1,), (2,), (3,)],
    "MATCH (z:Person)-[:OWNS]->(g) WITH g AS h WHERE h._id = 1 RETURN h._id": [(1,), (1,)],
    "MATCH (z:Person)-[:OWNS]->(g) WITH g AS h, count(*) AS n RETURN h._id, n": [(1, 2), (2, 1)],
    "MATCH (z:Person)-[x]->(g) RETURN z._id, g._id": [(1, 1), (1, 2), (2, 2), (3, 1), (3, 1)],
    "MATCH (z:Person)-[x]->(g) WITH g AS h RETURN h._id": [(1,), (1,), (1,), (2,), (2,)],
    "MATCH (z:Person)-[x]->(g) WHERE g._id = 1 RETURN g.name": [("Ann",), ("Rex",), ("Rex",)],
    "MATCH (n) RETURN n._id": [(1,), (1,), (2,), (2,), (3,)],
    "MATCH (n:Person|Pet) RETURN n._id": [(1,), (1,), (2,), (2,), (3,)],
    "MATCH (n) WHERE n._id = 1 RETURN n.name": [("Ann",), ("Rex",)],
}


@pytest.mark.parametrize("query", [*_WALKS, *_NO_SUCH_HOP, *_KEYS])
def test_the_rows_are_neo4js(s, query):
    expected = {**_WALKS, **_NO_SUCH_HOP, **_KEYS}[query]
    assert _rows(s.run(query)) == sorted(map(repr, expected))


@pytest.mark.parametrize("query", [*_NO_SUCH_HOP, *_KEYS])
def test_a_hop_passes_governance(s, query):
    assert violations(s, query) == []


def test_the_id_of_nodes_with_keys_of_several_types_compares_as_text(s):
    """A node the session made has its own handle for ``_id``, beside the model's numbers."""
    s.run("CREATE (:Man {name: 'Di'})-[:HAS]->(:Hat {name: 'fedora'})")
    assert _rows(s.run("MATCH (n) WHERE n._id = 1 RETURN n.name")) == ["('Ann',)", "('Rex',)"]
    read = "MATCH (z:Man)-[x]->(g) RETURN z._id IS NULL, g._id IS NULL"
    assert _rows(s.run(read)) == ["(False, False)"]
