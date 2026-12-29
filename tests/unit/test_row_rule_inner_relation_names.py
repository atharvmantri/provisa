# Copyright (c) 2026 SimpleIsHard LLC
# Canary: 5d0c8f3e-7a41-4e2b-b6d9-1f83c27a9e54
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A row rule reads each name in it as PostgreSQL does, whatever its own relations are called
(REQ-039, REQ-1676, REQ-2188): a table's column by the table's schema and name, past a nearer
relation of the same name. A read, a DELETE and an UPDATE admit the same rows, on PostgreSQL and
DuckDB, and a rule that saves is read."""

# Requirements: REQ-039, REQ-1676, REQ-2188

from __future__ import annotations

import duckdb
import pytest

from provisa.compiler.rls_validate import validate_rls_predicate
from provisa.compiler.stage2 import GovernanceContext, _own_rule
from provisa.core.env_changes import LOG_ROW
from provisa.transpiler.transpile import transpile
from tests.governed_pg import governed_database
from tests.sql_text import apply_governance
from tests.unit.rule_naming_fixture import PLAIN_NAMING
from tests.unit.test_write_rule_binds_its_target import _gov as _bound_gov

_ROWS = {
    "public.orders": [
        {"id": 1, "fare": 10, "note": None},
        {"id": 2, "fare": 20, "note": None},
    ],
    "public.cells": [{"id": 1, "size": 7}, {"id": 2, "size": 8}],
    "archive.orders": [{"id": 2, "fare": 20}, {"id": 3, "fare": 9}],
}
_IDS = {"public.orders": 1, "public.cells": 2, "archive.orders": 3}
_COLUMNS = {
    1: [("id", "integer"), ("fare", "integer"), ("note", "varchar")],
    2: [("id", "integer"), ("size", "integer")],
    3: [("id", "integer"), ("fare", "integer")],
}

#: Each rule, and the ids of the rows PostgreSQL admits by it as written.
_RULES = {
    "outer table by schema, none": (
        "EXISTS (SELECT 1 FROM archive.orders WHERE EXISTS "
        "(SELECT 1 FROM public.cells orders WHERE archive.orders.id = 1))",
        [],
    ),
    "outer table by schema, joined to the row": (
        "EXISTS (SELECT 1 FROM archive.orders WHERE EXISTS (SELECT 1 FROM public.cells orders "
        "WHERE archive.orders.id = orders.id AND orders.id = public.orders.id))",
        [2],
    ),
    "a column the nearer relation lacks": (
        "EXISTS (SELECT 1 FROM archive.orders WHERE EXISTS (SELECT 1 FROM public.cells orders "
        "WHERE archive.orders.fare = 20 AND orders.id = public.orders.id AND orders.size = 7))",
        [1],
    ),
    "its own table by schema": (
        "EXISTS (SELECT 1 FROM public.orders WHERE EXISTS (SELECT 1 FROM public.cells orders "
        "WHERE public.orders.id = 3 AND orders.id = 2))",
        [],
    ),
    "names apart by letter case": (
        "EXISTS (SELECT 1 FROM archive.orders orders WHERE EXISTS "
        '(SELECT 1 FROM public.cells "Orders" WHERE orders.id = 1 AND "Orders".id = 2))',
        [],
    ),
    "two schemas in one from": (
        "EXISTS (SELECT 1 FROM public.orders JOIN archive.orders "
        "ON public.orders.id = archive.orders.id WHERE archive.orders.id = 3)",
        [],
    ),
    "a derived table beside its own table": (
        "EXISTS (SELECT 1 FROM public.orders JOIN "
        "(SELECT orders.id FROM public.cells orders WHERE public.orders.id = 2) q ON true)",
        [2],
    ),
    "a derived table, a bare name": (
        "EXISTS (SELECT 1 FROM archive.orders WHERE archive.orders.id = 3 AND EXISTS "
        "(SELECT 1 FROM public.orders o JOIN (SELECT z.id FROM public.cells z WHERE fare = 20) q "
        "ON true))",
        [],
    ),
    "a lateral derived table": (
        "EXISTS (SELECT 1 FROM archive.orders JOIN LATERAL (SELECT orders.id FROM "
        "public.cells orders WHERE archive.orders.id = 1) q ON true)",
        [],
    ),
    "an on after a comma": (
        "EXISTS (SELECT 1 FROM public.orders, public.cells z JOIN public.cells m "
        "ON m.id = z.id AND public.orders.id = 2)",
        [2],
    ),
    "an on of a join nested in another": (
        "EXISTS (SELECT 1 FROM public.orders JOIN public.cells z JOIN public.cells m "
        "ON public.orders.id = 2 ON true)",
        [2],
    ),
}
_CASES = pytest.mark.parametrize(("rule", "ids"), list(_RULES.values()), ids=list(_RULES))


def _gov(rule: str) -> GovernanceContext:
    gov = _bound_gov(rule)
    gov.table_map = {**_IDS, "cells": 2}
    gov.full_names = {tid: (name.split(".")[0], name.split(".")[1]) for name, tid in _IDS.items()}
    gov.all_columns = dict(_COLUMNS)
    gov.pk_columns = {tid: ["id"] for tid in _COLUMNS}
    return gov


@pytest.fixture(scope="module")
def pg(embedded_postgres):
    return governed_database(embedded_postgres, "test_row_rule_inner_relation_names")


def _duckdb(statement: str, answer: str | None = None) -> list[tuple]:
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS public")
        con.execute("CREATE SCHEMA archive")
        for name, rows in _ROWS.items():
            columns = ", ".join(
                f"{c} {'VARCHAR' if t == 'varchar' else 'BIGINT'}" for c, t in _COLUMNS[_IDS[name]]
            )
            con.execute(f"CREATE TABLE {name} ({columns})")
            for row in rows:
                marks = ", ".join("?" for _ in row)
                con.execute(f"INSERT INTO {name} VALUES ({marks})", list(row.values()))
        done = con.execute(transpile(statement, "duckdb", generated=False))
        return sorted((done if answer is None else con.execute(answer)).fetchall())


@_CASES
def test_the_expected_rows_are_postgresqls_own(pg, rule, ids):
    raw = f"SELECT id FROM public.orders WHERE {rule}"
    assert pg.answer(raw, _ROWS) == [(i,) for i in ids]


def test_postgresql_shows_a_groups_on_nothing_outside_its_parentheses(pg):
    raw = (
        "SELECT id FROM public.orders WHERE EXISTS (SELECT 1 FROM public.orders JOIN "
        "(public.cells z JOIN public.cells m ON orders.fare > 15) ON true)"
    )
    assert pg.answer(raw, _ROWS) == [(2,)]


@pytest.mark.parametrize("alias", ["", "orders", "cells", "z", "q"])
@_CASES
def test_a_read_returns_the_rules_rows(pg, rule, ids, alias):
    governed = apply_governance(
        f"SELECT id FROM public.orders {alias}", _gov(rule), session_vars={}
    )
    want = [(i,) for i in ids]
    assert (sorted(pg.answer(governed, _ROWS)), _duckdb(governed)) == (want, want), governed


@pytest.mark.parametrize("alias", ["orders", "cells", LOG_ROW])
@_CASES
def test_the_rule_over_a_row_under_any_name_admits_its_rows(pg, rule, ids, alias):
    """As a change log's versions and a member's flag read it."""
    applied = _own_rule(_gov(rule), 1, _gov(rule).rls_rules[1], alias).sql(dialect="postgres")
    statement = f'SELECT "{alias}".id FROM public.orders AS "{alias}" WHERE {applied}'
    want = [(i,) for i in ids]
    assert (sorted(pg.answer(statement, _ROWS)), _duckdb(statement)) == (want, want), statement


@pytest.mark.parametrize("alias", ["", "AS cells"])
@_CASES
def test_a_write_touches_the_rows_a_read_returns(pg, rule, ids, alias):
    every = [(r["id"], r["fare"], r["note"]) for r in _ROWS["public.orders"]]
    for sql, after in (
        (f"DELETE FROM public.orders {alias}", [r for r in every if r[0] not in ids]),
        (
            f"UPDATE public.orders {alias} SET note = 'x'",
            [(*r[:2], "x") if r[0] in ids else r for r in every],
        ),
    ):
        governed = apply_governance(sql, _gov(rule), session_vars={})
        assert sorted(pg.written(governed, _ROWS).after["public.orders"]) == after, governed
        assert _duckdb(governed, "SELECT * FROM public.orders") == after, governed


@_CASES
def test_the_rule_saves(rule, ids):
    registry = [
        {
            "id": tid,
            "source_id": "pg",
            "schema_name": name.split(".")[0],
            "table_name": name.split(".")[1],
            "domain_id": name.split(".")[0],
            "columns": [{"column_name": c, "data_type": t} for c, t in _COLUMNS[tid]],
        }
        for name, tid in _IDS.items()
    ]
    assert validate_rls_predicate(rule, registry[:1], registry, naming=PLAIN_NAMING) is None


@pytest.mark.parametrize("dialect", ["postgres", "duckdb", "trino", "clickhouse"])
def test_each_relation_of_the_rule_is_read_by_a_name_of_its_own(dialect):
    rule, _ = _RULES["outer table by schema, joined to the row"]
    governed = apply_governance("SELECT id FROM public.orders", _gov(rule), session_vars={})
    text = transpile(governed, dialect, generated=False).replace('"', "").replace("`", "")
    assert "archive.orders AS _provisa_rule_0" in text
    assert "public.cells AS _provisa_rule_1" in text
    assert "_provisa_rule_0.id = _provisa_rule_1.id" in text
    assert "_provisa_rule_1.id = _provisa_source.id" in text


def test_a_member_of_an_aliased_group_is_told_from_a_nearer_one_of_its_name():
    """The members of a join group under an alias keep their names, except one another relation
    around its column would answer."""
    rule = (
        "EXISTS (SELECT 1 FROM ((SELECT 1 AS id) m JOIN archive.orders ON m.id = archive.orders.id "
        "AND EXISTS (SELECT 1 FROM ((SELECT 2 AS id) k JOIN public.cells orders "
        "ON orders.id = k.id AND archive.orders.id = 1) h)) g)"
    )
    applied = _own_rule(_gov(rule), 1, _gov(rule).rls_rules[1], "r").sql(dialect="postgres")
    statement = f"SELECT r.id FROM public.orders AS r WHERE {applied}"
    assert '"archive"."orders" AS "_provisa_rule_' in applied, applied
    assert _duckdb(statement) == [], statement
