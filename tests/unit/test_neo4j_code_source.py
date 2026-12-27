# Copyright (c) 2026 Kenneth Stott
# Canary: 6b3f8d24-9a1c-4e57-b2d0-c4e7a9f1b836
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A Neo4j source's built-in code (REQ-2491): read live only by a source that asks, its tables its
registered Cypher, and each read compiled into the table's Cypher as a subquery with the filters,
order and limit Neo4j answers as the engine does after it -- never one that could drop a row the
engine keeps."""

# Requirements: REQ-2491

from __future__ import annotations

import json

import pytest

from provisa.api_source.models import ApiColumn, ApiColumnType
from provisa.codesource.bundle import BundleRefused
from provisa.codesource.languages import (
    ATTACHED_CODE_TYPES,
    BUILTIN_TYPES,
    LIVE_BY_CHOICE_TYPES,
    served_by_code,
)
from provisa.neo4j import code_source as nc
from provisa.neo4j.source import Neo4jSourceConfig, build_endpoint

pytestmark = pytest.mark.unit

CYPHER = "MATCH (p:Person) RETURN p.name AS name, p.age AS age, p.score AS score, p.born AS born"
TYPED = [
    ("name", ApiColumnType.string),
    ("age", ApiColumnType.integer),
    ("score", ApiColumnType.number),
    ("born", ApiColumnType.date),
]
ALL = [n for n, _ in TYPED]


def _endpoint(query: str = CYPHER, typed=TYPED, table: str = "people"):
    cfg = Neo4jSourceConfig(source_id="neo", host="h", port=7474, database="graph")
    return build_endpoint(cfg, table, query, [ApiColumn(name=n, type=t) for n, t in typed])


def _config(query: str = CYPHER, typed=TYPED) -> dict:
    return nc.configuration(
        "neo", "http://h:7474/db/graph/tx/commit", None, [_endpoint(query, typed)]
    )


def _read(config: dict | None = None, **context):
    given = {"filters": [], "order_by": [], "limit": None, "columns": ALL, **context}
    return nc.compiled_read(config or _config(), "people", given)


def _wrapped(where: str | None, returned: str, order: str | None = None, limit=None) -> str:
    statement = f"CALL {{\n{CYPHER}\n}}\n"
    if where:
        statement += f"WITH * WHERE {where}\n"
    statement += f"RETURN {returned}"
    if order:
        statement += f"\nORDER BY {order}"
    if limit is not None:
        statement += f"\nLIMIT {limit}"
    return statement


# -- live is the source's choice ----------------------------------------------------------------


def test_neo4j_is_a_built_in_read_live_only_by_choice():
    assert "neo4j" in BUILTIN_TYPES and "neo4j" in ATTACHED_CODE_TYPES
    assert "neo4j" in LIVE_BY_CHOICE_TYPES
    assert served_by_code("neo4j", {"reach": "scan"})
    assert not served_by_code("neo4j", {})
    assert not served_by_code("neo4j", None)
    assert served_by_code("openapi", None)


# -- the code -----------------------------------------------------------------------------------


def test_the_tables_are_the_registered_cypher_and_columns():
    config = _config()
    assert config["tables"] == {
        "people": {
            "query": CYPHER,
            "columns": [{"name": n, "type": t.value} for n, t in TYPED],
        }
    }


def test_the_code_declares_each_table_with_its_columns_typed(tmp_path):
    nc.write_code(tmp_path, "neo", _config())
    code = nc.Neo4jCode.load(tmp_path)
    export = code.manifest().export("people")
    assert export.takes is not None
    operations = code.operations()
    assert operations["type"] == "neo4j"
    assert operations["url"] == "http://h:7474/db/graph/tx/commit"
    assert operations["tables"]["people"]["columns"] == {
        "name": "text",
        "age": "integer",
        "score": "number",
        "born": "date",
    }


def test_a_password_is_written_as_its_declared_secret(tmp_path):
    auth = {"type": "basic", "username": "neo", "password": "${secret:neo}"}
    config = {**_config(), "auth": auth}
    assert nc.declared_secrets("neo", auth) == {"credential": "${secret:neo}"}
    nc.write_code(tmp_path, "neo", config)
    written = json.loads((tmp_path / nc.CONFIG_FILE).read_text())
    assert written["auth"] == {
        "type": "basic",
        "username": "neo",
        "password": {"$secret": "credential"},
    }


def test_a_password_that_is_no_reference_is_refused_by_name():
    with pytest.raises(BundleRefused) as refused:
        nc.declared_secrets("neo", {"type": "basic", "username": "neo", "password": "plain"})
    assert refused.value.code == "codesource.credential_not_reference"
    assert "plain" not in str(refused.value)


# -- the reads ----------------------------------------------------------------------------------


def test_a_read_as_registered_is_the_cypher_as_registered():
    assert _read() == (CYPHER, {})


def test_filters_on_numbers_are_compared_as_the_flattener_coerces_them():
    statement, parameters = _read(
        filters=[
            {"column": "age", "op": "gt", "value": 30},
            {"column": "score", "op": "lte", "value": 2.5},
            {"column": "age", "op": "in", "value": [1, 2]},
        ]
    )
    where = "toInteger(`age`) > $p0 AND toFloat(`score`) <= $p1 AND toInteger(`age`) IN $p2"
    assert statement == _wrapped(where, "`name`, `age`, `score`, `born`")
    assert parameters == {"p0": 30, "p1": 2.5, "p2": [1, 2]}


def test_text_is_pushed_for_equality_and_membership_only():
    statement, parameters = _read(
        filters=[
            {"column": "name", "op": "eq", "value": "Ann"},
            {"column": "name", "op": "ne", "value": "Bob"},
            {"column": "name", "op": "in", "value": ["Cy", "Dee"]},
            {"column": "name", "op": "gt", "value": "M"},  # collation: not pushed
            {"column": "name", "op": "like", "value": "A%"},  # no Cypher LIKE: not pushed
        ],
        limit=10,
    )
    where = (
        "(`name` = $p0 OR (`name` >= '') IS NULL) AND (`name` <> $p1 OR (`name` >= '') IS NULL) "
        "AND (`name` IN $p2 OR (`name` >= '') IS NULL)"
    )
    # A filter left unpushed keeps the limit back: Neo4j would cut rows the engine keeps.
    assert statement == _wrapped(where, "`name`, `age`, `score`, `born`")
    assert parameters == {"p0": "Ann", "p1": "Bob", "p2": ["Cy", "Dee"]}


def test_a_date_column_is_never_filtered_in_cypher():
    """Neo4j's HTTP API answers a date as text, which a date literal compares with nothing."""
    statement, parameters = _read(
        filters=[{"column": "born", "op": "eq", "value": {"$day": "1990-01-02"}}], limit=3
    )
    assert statement == CYPHER and parameters == {}


def test_a_value_of_another_kind_than_its_column_is_not_pushed():
    statement, _ = _read(filters=[{"column": "age", "op": "eq", "value": "30"}], limit=1)
    assert statement == CYPHER
    statement, _ = _read(filters=[{"column": "age", "op": "eq", "value": True}])
    assert statement == CYPHER


def test_the_order_and_limit_are_pushed_when_whole():
    statement, parameters = _read(
        columns=["name"],
        filters=[{"column": "age", "op": "gte", "value": 18}],
        order_by=[
            {"column": "age", "descending": True, "nulls_first": True},
            {"column": "score", "descending": False, "nulls_first": False},
        ],
        limit=5,
    )
    assert statement == _wrapped(
        "toInteger(`age`) >= $p0",
        "`name`",
        "toInteger(`age`) DESC, toFloat(`score`)",
        5,
    )
    assert parameters == {"p0": 18}


@pytest.mark.parametrize(
    "key",
    [
        {"column": "name", "descending": False, "nulls_first": False},  # text: collation
        {"column": "age", "descending": False, "nulls_first": True},  # Neo4j: nulls last
        {"column": "age", "descending": True, "nulls_first": False},  # Neo4j: nulls first
    ],
)
def test_an_order_neo4j_would_give_otherwise_is_not_pushed_nor_the_limit(key):
    statement, _ = _read(columns=["name"], order_by=[key], limit=5)
    assert statement == _wrapped(None, "`name`")


def test_a_limit_alone_is_pushed():
    statement, _ = _read(limit=7)
    assert statement == _wrapped(None, "`name`, `age`, `score`, `born`", limit=7)


def test_a_read_of_no_column_reads_every_row():
    statement, _ = _read(columns=[])
    assert statement == _wrapped(None, "true AS `$row`")


def test_a_trailing_semicolon_and_comment_stay_inside_the_subquery():
    query = "MATCH (p:Person) RETURN p.name AS name; // the people"
    config = _config(query, [("name", ApiColumnType.string)])
    given = {"filters": [], "order_by": [], "limit": 1, "columns": ["name"]}
    statement, _ = nc.compiled_read(config, "people", given)
    assert statement == f"CALL {{\n{query}\n}}\nRETURN `name`\nLIMIT 1"


def test_a_column_named_past_a_plain_variable_leaves_the_read_unpushed():
    query = "MATCH (p) RETURN p.x AS `a``b`"
    config = _config(query, [("a`b", ApiColumnType.integer)])
    given = {"filters": [], "order_by": [], "limit": 1, "columns": ["a`b"]}
    assert nc.compiled_read(config, "people", given) == (query, {})


@pytest.mark.parametrize(
    ("query", "columns"),
    [
        ("MATCH (p:Person) RETURN p.name", ["p.name"]),  # unaliased: refused in a subquery
        ("MATCH (p:Person) RETURN count(p)", ["count(p)"]),
        ("CYPHER 5 MATCH (p:Person) RETURN p.name AS name", ["name"]),
        ("USE other MATCH (p:Person) RETURN p.name AS name", ["name"]),
        ("CALL db.labels()", ["label"]),  # no RETURN
        ("MATCH (p) RETURN true", ["true"]),
    ],
)
def test_a_cypher_that_cannot_be_a_subquery_is_sent_as_registered(query, columns):
    config = _config(query, [(c, ApiColumnType.string) for c in columns])
    given = {
        "filters": [{"column": columns[0], "op": "eq", "value": "x"}],
        "order_by": [],
        "limit": 1,
        "columns": columns,
    }
    assert nc.compiled_read(config, "people", given) == (query, {})


def test_a_union_and_an_inner_order_and_limit_are_wrapped_whole():
    query = (
        "MATCH (p:Person) RETURN p.name AS name ORDER BY name LIMIT 3 "
        "UNION MATCH (c:Company) RETURN c.name AS name"
    )
    config = _config(query, [("name", ApiColumnType.string)])
    given = {
        "filters": [{"column": "name", "op": "eq", "value": "Ann"}],
        "order_by": [],
        "limit": None,
        "columns": ["name"],
    }
    statement, parameters = nc.compiled_read(config, "people", given)
    assert statement == (
        f"CALL {{\n{query}\n}}\nWITH * WHERE (`name` = $p0 OR (`name` >= '') IS NULL)\n"
        "RETURN `name`"
    )
    assert parameters == {"p0": "Ann"}


def test_a_column_the_table_does_not_have_is_refused_by_name():
    with pytest.raises(nc.ReadRefused, match="people has no column nope"):
        _read(columns=["nope"])


def test_a_read_with_no_context_is_refused():
    with pytest.raises(nc.ReadRefused):
        nc.compiled_read(_config(), "people", None)


def test_the_worker_is_given_the_statement_its_parameters_and_a_mark(tmp_path):
    from provisa.neo4j.stop import MARK

    nc.write_code(tmp_path, "neo", _config())
    code = nc.Neo4jCode.load(tmp_path)
    given = {
        "filters": [{"column": "age", "op": "eq", "value": 3}],
        "order_by": [],
        "limit": None,
        "columns": ["age"],
    }
    first = code.read_context("people", given)
    second = code.read_context("people", given)
    assert first["statement"] == _wrapped("toInteger(`age`) = $p0", "`age`")
    assert first["parameters"] == {"p0": 3}
    assert set(first["mark"]) == {MARK}
    assert first["mark"][MARK] != second["mark"][MARK]  # each read's own
