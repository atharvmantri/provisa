# Copyright (c) 2026 Kenneth Stott
# Canary: 7d1e5b30-46fa-4c1b-9a57-2f8c0e6b2515
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A view is read by the names its columns are registered under, in the model's order, as a table is:
whatever rules a role has on it, and whether its SQL or its stored rows answer it. Read here over a
view two of whose registered names are the stored names of other columns of it."""

# Requirements: REQ-040, REQ-135, REQ-2163, REQ-2515

from __future__ import annotations

import duckdb
import pytest

import provisa.api.app as app_mod
from provisa.compiler.sql_validator import GovernanceRefused
from provisa.mv.models import MVDefinition, MVStatus
from provisa.security.masking import MaskingRule, MaskType
from tests.sql_text import lower_to_catalog_physical
from tests.unit import graph_table_model as model
from tests.unit.graph_table_model import CUSTOMERS, ORDERS, PARTY, PEOPLE, ROLE
from tests.unit.test_graph_table_rows import _answer, _cypher, _graph

LEGACY, ABOVE = 8, 9
_SQL = "SELECT id AS key, id * 1 AS cno, id + 1 AS id, name, region FROM {customers}"
#: Stored name, type, alias: ``id`` and ``key``, and ``name`` and ``region``, are crossed.
_COLUMNS = [
    ("key", "integer", "id"),
    ("cno", "integer", None),
    ("id", "integer", "seq_no"),
    ("name", "varchar", "region"),
    ("region", "varchar", "name"),
]
_ABOVE_COLUMNS = [("number", "integer", None), ("called", "varchar", None)]
_TABLES = dict(model.TABLES)
_RELATIONSHIPS = [
    *model.RELATIONSHIPS,
    model._relationship("legacy_of", ORDERS, "cust_no", LEGACY, "key"),
    model._relationship("cno_of", ORDERS, "cust_no", LEGACY, "cno", graphql_alias="by_cno"),
]
_STORED = pytest.mark.parametrize("stored", [None, MVStatus.FRESH], ids=["its SQL", "stored rows"])


@pytest.fixture(scope="module")
def engine():
    con = duckdb.connect()
    model.load(con, lambda source: con.execute(f"ATTACH ':memory:' AS {source}"))
    con.execute("ATTACH ':memory:' AS __derived__")
    con.execute("CREATE SCHEMA __derived__.sales")
    con.execute(
        "CREATE TABLE __derived__.sales.legacy AS " + _SQL.format(customers="pg.sales.customers")
    )
    # Where its build keeps them, for a statement that is routed.
    con.execute("CREATE SCHEMA pg.mv")
    con.execute("CREATE TABLE pg.mv.mv_legacy AS SELECT * FROM __derived__.sales.legacy")
    yield con
    con.close()


@pytest.fixture
def serve(monkeypatch):
    def served(*, stored: MVStatus | None = None, above: str = "SELECT 1", **rights):
        views = {
            LEGACY: ("__derived__", "sales", "legacy", _COLUMNS, []),
            ABOVE: ("__derived__", "sales", "above", _ABOVE_COLUMNS, []),
        }
        monkeypatch.setattr(model, "TABLES", {**_TABLES, **views})
        st = model.state(
            relationships=_RELATIONSHIPS,
            grounded=(LEGACY, PEOPLE),
            properties={"number": [(LEGACY, "key")], "called": [(LEGACY, "name")]},
            **rights,
        )
        for view, sql in {
            "legacy": _SQL.format(customers="sales.customers"),
            "above": above,
        }.items():
            st.view_sql_map[f"sales.{view}"] = lower_to_catalog_physical(sql, st.contexts[ROLE])
        if stored is not None:
            build = MVDefinition(
                id="view-sales.legacy",
                source_tables=[],
                target_catalog="pg",
                target_schema="mv",
                target_table="mv_legacy",
                sql="SELECT 1",
                semantic_sql="SELECT 1",
                view_schema="sales",
                view_table="legacy",
            )
            st.mv_registry.register(build)
            build.status = stored
            build.settled = build.definition
        monkeypatch.setattr(app_mod, "state", st)
        return st

    return served


def _mask(column: str) -> dict:
    rule = MaskingRule(mask_type=MaskType.constant, value="***")
    return {(LEGACY, ROLE): {column: (rule, "varchar")}}


_WHOLE = [(1, 1, 2, "Ada", "EU"), (2, 2, 3, "Bo", "US"), (3, 3, 4, "Cy", "EU")]
_CLASS_RULE = {PARTY: "number <> 2"}
#: What the role has: its rights; the view's rows; and the Class's, as (number, called).
_RIGHTS = {
    "nothing": ({}, _WHOLE, {(1, "Ada"), (2, "Bo"), (3, "Cy")}),
    "a rule on the Class": ({"rules": _CLASS_RULE}, _WHOLE, {(1, "Ada"), (3, "Cy")}),
    "a rule on the view": ({"rules": {LEGACY: "cno < 3"}}, _WHOLE[:2], {(1, "Ada"), (2, "Bo")}),
    # A row rule reads a stored name before a registered one, on a view as on a table.
    "a rule on both names": (
        {"rules": {LEGACY: "seq_no < 4 AND id > 2"}},
        _WHOLE[1:2],
        {(2, "Bo")},
    ),
    "a rule on each": (
        {"rules": {**_CLASS_RULE, LEGACY: "cno < 3"}},
        _WHOLE[:2],
        {(1, "Ada")},
    ),
    "a mask on the view": (
        {"rules": _CLASS_RULE, "masks": _mask("name")},
        [(*row[:3], "***", row[4]) for row in _WHOLE],
        {(1, "***"), (3, "***")},
    ),
    "a rule under the view": (
        {"rules": {**_CLASS_RULE, CUSTOMERS: "id < 3"}},
        _WHOLE[:2],
        {(1, "Ada")},
    ),
}
_RIGHTS_CASES = pytest.mark.parametrize(
    ("rights", "rows", "members"), _RIGHTS.values(), ids=_RIGHTS
)


@pytest.mark.asyncio
@_STORED
@_RIGHTS_CASES
async def test_a_view_gives_its_registered_names_in_order(
    engine, serve, stored, rights, rows, members
):
    serve(stored=stored, **rights)
    names = ["id", "cno", "seq_no", "region", "name"]
    assert await _answer(engine, "SELECT * FROM sales.legacy") == (names, rows)
    named = "SELECT id, seq_no, l.name FROM sales.legacy l"
    assert await _answer(engine, named) == (
        ["id", "seq_no", "name"],
        [(row[0], row[2], row[4]) for row in rows],
    )


@pytest.mark.asyncio
@_STORED
@_RIGHTS_CASES
async def test_a_stored_name_no_column_is_registered_by_reads_its_column(
    engine, serve, stored, rights, rows, members
):
    serve(stored=stored, **rights)
    for sql in (
        "SELECT key FROM sales.legacy WHERE key > 0 ORDER BY key",
        "SELECT l.key FROM sales.legacy l WHERE l.key > 0",
        "WITH c AS (SELECT key FROM sales.legacy GROUP BY key) SELECT key FROM c",
    ):
        assert await _answer(engine, sql) == (["key"], [(row[0],) for row in rows])


@pytest.mark.asyncio
@_STORED
@_RIGHTS_CASES
async def test_a_class_of_the_view_holds_the_same_rows_read_alone_and_at_an_edge(
    engine, serve, stored, rights, rows, members
):
    serve(stored=stored, **rights)
    _names, alone = await _answer(engine, "SELECT number, called FROM ontology.party")
    assert {row for row in alone if row != (None, None)} == members
    for edge in ("legacy_of", "cno_of"):
        pattern = f"(n IS party)<-[IS {edge}]-(o IS orders) COLUMNS (n.number, n.called)"
        _names, met = await _answer(engine, _graph(pattern))
        assert set(met) == {row for row in members if row[0] < 3}  # 3 placed no order


@pytest.mark.asyncio
@_STORED
@_RIGHTS_CASES
async def test_the_view_is_joined_by_either_name(engine, serve, stored, rights, rows, members):
    st = serve(stored=stored, **rights)
    placed = [(100, 1), (101, 1), (102, 2)]
    kept = [pair for pair in placed if pair[1] in {row[0] for row in rows}]
    for column in ("id", "key", "cno"):
        sql = (
            "SELECT o.id, l.id AS of FROM sales.orders o "
            f"JOIN sales.legacy l ON o.customer_id = l.{column}"
        )
        assert (await _answer(engine, sql))[1] == kept
    matched = "MATCH (o:Orders)-[:LEGACY_OF]->(l:Legacy) RETURN o.id AS id, l.id AS of"
    assert (await _answer(engine, _cypher(matched, st)))[1] == kept


@pytest.mark.asyncio
@_STORED
@_RIGHTS_CASES
@pytest.mark.parametrize("column", ["id", "key"])
async def test_a_view_of_the_view_reads_it_as_a_statement_does(
    engine, serve, stored, rights, rows, members, column
):
    serve(
        stored=stored,
        above=f"SELECT {column} AS number, name AS called FROM sales.legacy",
        **rights,
    )
    expected = [(row[0], row[4]) for row in rows]
    assert (await _answer(engine, "SELECT number, called FROM sales.above"))[1] == expected


@pytest.mark.asyncio
@_STORED
async def test_a_column_not_served_is_in_no_read_of_the_view(engine, serve, stored):
    serve(stored=stored, rules={PARTY: "called <> 'Bo'"}, hidden={LEGACY: {"region"}})
    names, rows = await _answer(engine, "SELECT * FROM sales.legacy")
    assert names == ["id", "cno", "seq_no", "region"]
    assert rows == [row[:4] for row in _WHOLE]
    _names, alone = await _answer(engine, "SELECT number, called FROM ontology.party")
    assert set(alone) == {(1, "Ada"), (3, "Cy")}
    pattern = "(n IS party)<-[IS legacy_of]-(o IS orders) COLUMNS (n.called)"
    assert set((await _answer(engine, _graph(pattern)))[1]) == {("Ada",)}


@pytest.mark.asyncio
@_STORED
async def test_a_rule_on_a_property_not_served_keeps_no_row(engine, serve, stored):
    serve(stored=stored, rules={PARTY: "called <> 'Bo'"}, hidden={LEGACY: {"name"}})
    _names, alone = await _answer(engine, "SELECT number FROM ontology.party")
    assert alone == []
    pattern = "(n IS party)<-[IS legacy_of]-(o IS orders) COLUMNS (n.number)"
    assert (await _answer(engine, _graph(pattern)))[1] == []


@pytest.mark.asyncio
@_STORED
async def test_a_rule_naming_no_column_of_the_class_is_refused_in_words(serve, stored, engine):
    serve(stored=stored, rules={PARTY: "nope <> 2"})
    pattern = "(n IS party)<-[IS legacy_of]-(o IS orders) COLUMNS (n.number)"
    with pytest.raises(PermissionError, match="'ontology.party' cannot be read: its row rule"):
        await _answer(engine, _graph(pattern))


@pytest.mark.asyncio
@_STORED
async def test_the_view_is_still_joined_by_a_relationship_alone(engine, serve, stored):
    serve(stored=stored)
    sql = "SELECT o.id FROM sales.orders o JOIN sales.legacy l ON o.customer_id = l.seq_no"
    with pytest.raises(GovernanceRefused, match="V002"):
        await _answer(engine, sql)


@pytest.mark.asyncio
async def test_a_class_reads_a_table_by_its_registered_names(engine, monkeypatch):
    crossed = [
        ("id", "integer", None),
        ("name", "varchar", "region"),
        ("region", "varchar", "name"),
    ]
    source, domain, name, _columns, rows = _TABLES[CUSTOMERS]
    tables = {**_TABLES, CUSTOMERS: (source, domain, name, crossed, rows)}
    monkeypatch.setattr(model, "TABLES", tables)
    monkeypatch.setattr(app_mod, "state", model.state(rules={PARTY: "name <> 'Bo'"}))
    _names, alone = await _answer(engine, "SELECT name FROM ontology.party")
    assert {row[0] for row in alone} == {"Ada", "Cy", "Di", "Ed", "Fay"}


@pytest.mark.asyncio
async def test_a_registered_column_its_sql_does_not_give_fails_only_a_read_of_it(engine, serve):
    serve(above="SELECT id AS number FROM sales.legacy")
    assert await _answer(engine, "SELECT number FROM sales.above") == (
        ["number"],
        [(1,), (2,), (3,)],
    )
    with pytest.raises(duckdb.BinderException, match="called"):
        await _answer(engine, "SELECT called FROM sales.above")
