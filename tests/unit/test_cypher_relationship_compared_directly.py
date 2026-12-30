# Copyright (c) 2026 Kenneth Stott
# Canary: 40a665c5-e4b3-4dc9-9587-cfd1f2ceb673
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Two hops of one MATCH are held to two relationships by comparing their rows, so that a read of
several hops reads each hop's table once (REQ-345). The relationship guard judges the statement
before that comparison is written: the comparison is written for the translator's own condition
alone, and one a client writes is refused as before (REQ-603).

Statements go through the compiled pipeline's own stage and are run on PostgreSQL."""

# Requirements: REQ-345, REQ-603, REQ-039

from __future__ import annotations

from collections import Counter
from itertools import product

import duckdb
import pytest
import sqlglot
import sqlglot.expressions as exp

from provisa.compiler.compiled_query_cache import CompiledQueryCache
from provisa.compiler.params import entry_statement
from provisa.compiler.rls import RLSContext, as_rule
from provisa.compiler.row_pairs import compared_directly, held_apart
from provisa.compiler.sql_validator import GovernanceRefused
from provisa.cypher.parser import parse_cypher
from provisa.gql.graph_rewriter import apply_graph_rewrites
from provisa.gql.label_map import CypherLabelMap
from provisa.gql.translator import cypher_to_sql
from provisa.pgwire.governed_plan import ModelView
from tests.governed_pg import governed_database
from tests.role_state import RoleState
from tests.unit.test_cypher_hops_of_one_type import (
    COLUMNS,
    MV,
    PAIRS,
    PAPERS,
    ROWS,
    TABLES,
    _edges,
    _from_one_paper,
    model_context,
)

_HELD = {
    f"public.{name}": [dict(zip(cols, row)) for row in ROWS[table_id]]
    for table_id, (name, cols) in COLUMNS.items()
}


@pytest.fixture(scope="module")
def pg(embedded_postgres):
    return governed_database(embedded_postgres, "test_cypher_relationship_compared_directly")


@pytest.fixture(autouse=True)
def _org(bind_org):
    bind_org("org-a")


@pytest.fixture
def governed(monkeypatch):
    """The statement ``tree`` governed by the compiled stage, for a role held to the registered
    relationships of the model of ``columns``."""
    import provisa.api.app as app_mod
    from provisa.pgwire import _pipeline

    async def _govern(tree, columns, *, rules=None, views=None):
        state = RoleState(
            admin_db=None,
            contexts={"admin": model_context(columns)},
            rls_contexts={"admin": RLSContext(rules=rules) if rules else RLSContext.empty()},
            roles={
                "admin": {"id": "admin", "capabilities": ["full_results"], "domain_access": ["*"]}
            },
            masking_rules={},
            tables=TABLES,
            source_types={"pg": "postgresql"},
            source_dialects={"pg": "postgres"},
            source_catalogs={"pg": "pg"},
            relationships=[],
            metrics={},
            federation_engine=None,
            view_sql_map=views,
            security_high=False,
            schema_boot_id="test-boot",
            schema_version=1,
            compiled_query_cache=CompiledQueryCache(),
            role_build_inputs={"withdrawn_tables": []},
            model_stamp=1,
            tracked_functions={},
            tracked_webhooks={},
        )
        monkeypatch.setattr(app_mod, "state", state, raising=False)
        statement = entry_statement(tree, [])
        return await _pipeline._govern_compiled(
            statement, ModelView(state, "admin", statement.text), {}, sdl_joins=False
        )

    return _govern


def _translated(columns: tuple[str, ...], query: str) -> exp.Expr:
    label_map = CypherLabelMap.from_schema(
        model_context(columns), domain_access=["*"], all_tables=TABLES
    )
    sql, _, graph_vars = cypher_to_sql(parse_cypher(query), label_map, {})
    return apply_graph_rewrites(sql, graph_vars, label_map)


def _reads(tree: exp.Expr) -> Counter:
    return Counter(t.name for t in tree.find_all(exp.Table))


def _answered(pg, ran) -> list[tuple]:
    """What ``ran`` reads of the rows: its source is one database, which names no catalog."""
    tree = ran.governed_tree.copy()
    for table in tree.find_all(exp.Table):
        table.set("catalog", None)
    return pg.answer(tree.sql(dialect="postgres"), _HELD)


_THREE_HOPS = (
    "MATCH (p:Papers)-[:MOVES]->(v:Venues)<-[:MOVES]-(q:Papers)-[:MOVES]->(w:Venues) "
    "RETURN p.id, v.id, q.id, w.id"
)


def _three_hops(columns: tuple[str, ...]) -> Counter:
    edges = list(enumerate(_edges(columns)))
    return Counter(
        (p, v, q, w)
        for i, (p, v, _) in edges
        for j, (q, x, _) in edges
        for k, (r, w, _) in edges
        if v == x and q == r and len({i, j, k}) == 3
    )


@pytest.mark.parametrize(
    ("column", "reads"),
    [("f", {"mv": 3, "papers": 2, "venues": 2}), ("a", {"papers": 2, "venues": 2})],
)
async def test_each_hops_table_is_read_once(governed, pg, column, reads):
    tree = _translated((column,), _THREE_HOPS)
    assert tree.find(exp.Exists)  # what the guard judges
    ran = await governed(tree, (column,))
    assert not ran.governed_tree.find(exp.Exists)
    assert _reads(ran.governed_tree) == reads
    assert Counter(_answered(pg, ran)) == _three_hops((column,))
    assert tree.find(exp.Exists)  # the surface keeps its translation


@pytest.mark.parametrize("columns", [*PAIRS, ("a",), ("f",)])
async def test_the_rows_are_those_of_two_relationships(governed, pg, columns):
    hops = "(p)-[:MOVES]->(v:Venues), (p)-[:MOVES]->(w:Venues)"
    found = _from_one_paper(columns, one_match=True)
    for query, expected in (
        (f"MATCH {hops.replace('(p)', '(p:Papers)', 1)} RETURN p.id, v.id, w.id", found),
        (
            f"MATCH (p:Papers) OPTIONAL MATCH {hops} RETURN p.id, v.id, w.id",
            found
            + [(r[0], None, None) for r in ROWS[PAPERS] if r[0] not in {p for p, _, _ in found}],
        ),
    ):
        ran = await governed(_translated(columns, query), columns)
        assert Counter(_answered(pg, ran)) == Counter(expected)


async def test_a_row_rule_holds_on_each_hop(governed, pg):
    """Junction row 92 (paper 10 to venue 3) is out of the role's rows."""
    query = "MATCH (v:Venues)<-[:MOVES]-(p:Papers)-[:MOVES]->(w:Venues) RETURN p.id, v.id, w.id"
    tree = _translated(("f",), query)
    ran = await governed(tree, ("f",), rules={MV: as_rule("g <> 1")})
    assert not ran.governed_tree.find(exp.Exists)
    assert _answered(pg, ran) == []


async def test_a_statement_reading_a_view_reads_each_hop_once(governed, pg):
    """The mark is kept where a view's SQL is put in the statement."""
    # Each venue once: the junction names the three of them in f.
    view = {"public.venues": "SELECT f AS id, f AS name FROM public.mv"}
    tree = _translated(("f",), _THREE_HOPS)
    ran = await governed(tree, ("f",), views=view)
    assert not ran.governed_tree.find(exp.Exists)
    assert _reads(ran.governed_tree) == {"mv": 3 + 2, "papers": 2}
    assert Counter(_answered(pg, ran)) == _three_hops(("f",))


_JOINED = (
    "SELECT p.id FROM public.papers AS p JOIN public.mv AS a ON p.id = a.paper_id "
    "JOIN public.mv AS b ON p.id = b.paper_id WHERE {condition}"
)
_COMPARED = "NOT (a.paper_id = b.paper_id AND a.f = b.f)"
_AS_A_FILTER = (
    "NOT EXISTS(SELECT 1 FROM public.mv AS g WHERE g.paper_id = a.paper_id "
    "AND g.paper_id = b.paper_id AND g.f = a.f AND g.f = b.f)"
)


async def test_the_comparison_a_client_writes_is_refused(governed):
    for condition in (_COMPARED, f"({_COMPARED} OR a.f IS NULL)"):
        tree = sqlglot.parse_one(_JOINED.format(condition=condition), read="postgres")
        with pytest.raises(GovernanceRefused) as refused:
            await governed(tree, ("f",))
        assert {v.code for v in refused.value.violations} == {"V002"}


@pytest.mark.parametrize(
    "said",
    ["", " /* sqlglot.meta provisa_held_apart=true */", " /* sqlglot.meta _HELD_APART=true */"],
)
async def test_a_condition_that_reads_like_the_translators_is_left_as_written(governed, said):
    """By its mark alone, which no text carries: never by its shape."""
    tree = sqlglot.parse_one(_JOINED.format(condition=_AS_A_FILTER + said), read="postgres")
    ran = await governed(tree, ("f",))
    assert ran.governed_tree.find(exp.Exists)
    assert _reads(ran.governed_tree)["mv"] == 3


@pytest.mark.parametrize("width", [1, 2])
def test_the_comparison_answers_as_the_filter_does_where_a_column_is_null(width):
    """Every pair of rows of a table whose columns may be null, and a row an outer join left
    null."""
    names = ["k", "m"][:width]
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({', '.join(f'{n} INT' for n in names)})")
    marks = ", ".join("?" for _ in names)
    con.executemany(f"INSERT INTO t VALUES ({marks})", list(product([None, 1, 2], repeat=width)))
    apart = held_apart(
        exp.to_table("t").as_("again"),
        [(exp.column(n, "again"), exp.column(n, "l"), exp.column(n, "r")) for n in names],
    )
    rows = f"(SELECT * FROM t UNION ALL SELECT {', '.join('NULL' for _ in names)})"
    read = sqlglot.parse_one(f"SELECT * FROM {rows} AS l CROSS JOIN {rows} AS r", read="duckdb")
    judged = read.where(apart)
    ran = compared_directly(judged.copy())
    assert judged.find(exp.Exists) and not ran.find(exp.Exists)
    # Trino has no IS NOT TRUE: the nulls are told by tests of their own.
    assert ran.sql(dialect="trino").count("IS NULL") == 2 * width
    answers = [Counter(con.execute(s.sql(dialect="duckdb")).fetchall()) for s in (judged, ran)]
    assert answers[0] == answers[1]
    assert sum(answers[0].values()) == (3**width + 1) ** 2 - 2**width


def test_only_the_marked_condition_is_written_again():
    """A condition beside the marked one, equal to it in text, stays."""
    apart = held_apart(
        exp.to_table("t").as_("again"),
        [(exp.column("k", "again"), exp.column("k", "l"), exp.column("k", "r"))],
    )
    same = sqlglot.parse_one(apart.sql(dialect="postgres"), read="postgres")
    tree = exp.select("l.k").from_("t AS l").join("t AS r", on="TRUE").where(apart, same)
    ran = compared_directly(tree)
    assert len(list(ran.find_all(exp.Exists))) == 1
