"""Temporary: which kinds a RETURN of no aggregate answers on each engine."""

import pytest
from tests.unit.test_cypher_graph_values_grouped import *  # noqa: F403
from tests.unit.test_cypher_graph_values_grouped import KINDS, PATTERNS, _label_map, _people_map

for _n in [n for n in globals() if n.startswith("test_")]:
    del globals()[_n]


@pytest.mark.parametrize("engine", ["clickhouse", "postgres"])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_plain(request, engine, pattern):
    ask = request.getfixturevalue(f"{engine}_ask")
    columns, match = PATTERNS[pattern]
    said = []
    more = {
        k: (k + " AS of", None)
        for k in ("nodes(path)", "relationships(path)", "length(path)", "startNode(r)")
    }
    for kind, (text, _) in (KINDS | more).items():
        try:
            ask(_label_map(columns), f"{match} RETURN {text}")
        except Exception as e:
            said.append(
                f"PLAIN {engine} {pattern} {kind}: {type(e).__name__} {' '.join(str(e).split())[:200]}"
            )
    for kinds in [("boss",), ("pair",)]:
        try:
            ask(
                _people_map(kinds),
                "MATCH (a:People) OPTIONAL MATCH (a)-[r:KNOWS]-(b:People) RETURN r",
            )
            ask(_people_map(kinds), "MATCH (n) RETURN n")
        except Exception as e:
            said.append(
                f"PLAIN {engine} either {kinds}: {type(e).__name__} {' '.join(str(e).split())[:200]}"
            )
    assert not said, "\n".join(said)
