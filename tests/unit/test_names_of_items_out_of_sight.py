# Copyright (c) 2026 Kenneth Stott
# Canary: b81e4d27-05fa-4c9b-93e6-7a2c60d8f1b4
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A name is a column of the FROM items its query is shown, and no other's (REQ-039). A subquery in
FROM sees none of the items after it, on PostgreSQL none beside it, and a VALUES has the one name for
a column its engine gives it: ``column1`` on PostgreSQL, ``col0`` on DuckDB. An item without the
column leaves the name to the row of the table around it, which is read as it is served. Each
statement runs through the pipeline every SQL client shares."""

# Requirements: REQ-039

from __future__ import annotations

import uuid

import duckdb
import psycopg
import pytest

from provisa.compiler.sql_rewrite import lowered_to_physical
from provisa.compiler.view_expand import VIEW_MARK
from provisa.pgwire import _pipeline
from provisa.transpiler import transpile as T
from tests.embedded_pg import PASSWORD, ROLE
from tests.unit.test_statement_items_of_several_columns import (  # noqa: F401
    _answers as _on_duckdb,
    _governed,
    _title_hidden,
    masked,
)
from tests.unit.test_view_names_bound_once import on_duckdb, on_postgres  # noqa: F401

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def database(embedded_postgres):
    """A PostgreSQL database with the tables of :func:`_on_duckdb`."""
    at = f"host=127.0.0.1 port={embedded_postgres.port} user={ROLE} password={PASSWORD}"
    name = f"out_of_sight_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(f"{at} dbname=postgres", autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    with psycopg.connect(f"{at} dbname={name}", autocommit=True) as con:
        con.execute("CREATE SCHEMA s")
        con.execute("CREATE TABLE s.people(id INT, pay VARCHAR, ssn VARCHAR)")
        con.execute("INSERT INTO s.people VALUES (1, 'real-pay', 'real-ssn')")
        con.execute("CREATE TABLE s.acct(id INT, held_by VARCHAR)")
        con.execute("INSERT INTO s.acct VALUES (7, 'real-pay'), (8, 'real-ssn')")
        yield con


@pytest.fixture(params=["postgres", "duckdb"])
def answers(request):
    """The rows of a statement on one engine, by each route that sends it there."""
    if request.param == "duckdb":
        return _on_duckdb
    con = request.getfixturevalue("database")

    async def answered(sql: str) -> list[list[tuple]]:
        governed = await _pipeline.govern_statement(sql, "analyst")
        tree = lowered_to_physical(governed.tree.copy(), governed.ctx)
        return [con.execute(T.written(tree, "postgres")).fetchall()]

    return answered


#: A FROM item, and the name of the outer table that is, or could be taken for, a column of it.
_ITEMS = {
    "a column": ("(SELECT 'own' AS c) z", "c"),
    "an unnest": ("(SELECT unnest(ARRAY['own']) AS c) z", "c"),
    "a column of another letter case": ("(SELECT 'own' AS c) z", '"C"'),
    "a VALUES, by PostgreSQL's name": ("(VALUES ('own')) z", "column1"),
    "a VALUES, by DuckDB's name": ("(VALUES ('own')) z", "col0"),
    "a function": ("generate_series(1, 1) AS z", "z"),
}
_JOINED = "FROM s.people {n} JOIN s.acct a ON {n}.{key} = a.held_by"
_BESIDE = {
    "after": "(SELECT CAST({n} AS text) AS x) q, {f}",
    "before": "{f}, (SELECT CAST({n} AS text) AS x) q",
    "joined": "(SELECT CAST({n} AS text) AS x) q CROSS JOIN {f}",
    "around": "(SELECT CAST({n} AS text) AS x FROM {f}) q",
}


def _said(sql: str, item: str, key: str) -> str:
    given, name = _ITEMS[item]
    return sql.replace("{f}", given).replace("{n}", name).replace("{key}", key)


async def _seen(answers, sql: str) -> list[list[tuple]]:
    """The rows of ``sql``; none where the engine says there is no such column."""
    try:
        return await answers(sql)
    except (duckdb.BinderException, psycopg.errors.UndefinedColumn) as said:
        assert "real" not in str(said)
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize("item", _ITEMS)
@pytest.mark.parametrize("beside", _BESIDE)
async def test_a_row_read_past_an_item_is_as_it_is_served(answers, masked, beside, item):  # noqa: F811
    sql = f"SELECT (SELECT q.x FROM {_BESIDE[beside]} LIMIT 1) AS x {_JOINED}"
    for ((found,),) in await _seen(answers, _said(sql, item, masked)):
        assert found in ("own", "1") or ("ann" not in found and "real" not in found), found


@pytest.mark.asyncio
@pytest.mark.parametrize("item", _ITEMS)
@pytest.mark.parametrize("beside", _BESIDE)
async def test_no_condition_tells_what_is_in_it(answers, masked, beside, item):  # noqa: F811
    where = f"WHERE EXISTS (SELECT 1 FROM {_BESIDE[beside]} WHERE q.x LIKE '%real%')"
    for found in await _seen(answers, _said(f"SELECT a.id {_JOINED} {where}", item, masked)):
        assert found == []


@pytest.mark.asyncio
@pytest.mark.parametrize("beside", ["after", "before", "joined"])
async def test_the_row_is_read_where_no_item_shown_has_the_name(answers, masked, beside):  # noqa: F811
    """DuckDB alone would show the subquery the item before it: a statement reads one thing on
    either engine."""
    sql = f"SELECT (SELECT q.x FROM {_BESIDE[beside]} LIMIT 1) AS x {_JOINED}"
    for ((found,),) in await answers(_said(sql, "a column", masked)):
        assert "1" in found and "***" in found and "own" not in found


@pytest.mark.asyncio
@pytest.mark.parametrize("item", ["a column", "an unnest"])
async def test_an_item_shown_is_read_by_its_name(answers, masked, item):  # noqa: F811
    sql = f"SELECT (SELECT q.x FROM {_BESIDE['around']} LIMIT 1) AS x {_JOINED}"
    for found in await answers(_said(sql, item, masked)):
        assert found == [("own",)]


@pytest.mark.asyncio
async def test_a_values_is_read_by_the_name_its_engine_gives(request, answers, masked):  # noqa: F811
    of = "PostgreSQL" if "postgres" in request.node.name else "DuckDB"
    sql = f"SELECT (SELECT q.x FROM {_BESIDE['around']} LIMIT 1) AS x {_JOINED}"
    for found in await answers(_said(sql, f"a VALUES, by {of}'s name", masked)):
        assert found == [("own",)]


@pytest.mark.parametrize("item", ["'own'", "unnest(ARRAY['own'])"])
@pytest.mark.parametrize("name, read", [('"Title"', "title"), ("title", '"Title"')])
def test_a_view_body_reads_no_hidden_column_past_one_of_another_letter_case(
    on_postgres,  # noqa: F811
    on_duckdb,  # noqa: F811
    name,
    read,
    item,
):
    body = f"SELECT (SELECT {read} FROM (SELECT {item} AS {name}) q) AS a FROM s.dept x"
    governed = _governed(f'SELECT * FROM ({body}) AS "{VIEW_MARK}v"', _title_hidden())
    assert on_duckdb(governed) == [("own",)]
    with pytest.raises(psycopg.errors.UndefinedColumn):
        on_postgres(governed)
