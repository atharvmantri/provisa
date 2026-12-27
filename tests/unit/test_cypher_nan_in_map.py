# Copyright (c) 2026 Kenneth Stott
# Canary: 8d2f6a1c-4e97-4b3a-9c05-7a1e3b6d2f48
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A NaN or an infinity inside a map or a list the engine builds as JSON (REQ-778).

JSON has no form for either. DuckDB wrote one as a bare NaN, PostgreSQL and Trino as the text
"NaN", which reads as a string. Each engine now writes it as the object a client's map writes it
as (given_maps), which the answer reads back as the float it is: Cypher over HTTP refuses a
returned value holding it, and Bolt answers the float. A text "NaN" stays a text, and a map's
float that is not returned is refused by nothing. The engines' own answers are proven in
tests/integration/test_cypher_nan_in_map_engines.py."""

# Requirements: REQ-778

from __future__ import annotations

import json
import math

import duckdb
import pytest

from provisa.cypher.parser import parse_cypher
from provisa.gql.assembler import NumberTexts, assemble_rows, non_finite
from provisa.gql.label_map import CypherLabelMap
from provisa.gql.translator import cypher_to_sql
from provisa.transpiler.transpile import transpile, transpile_to_duckdb
from tests.unit.test_cypher_error_codes import _semantic
from tests.unit.test_cypher_junction_relationships import _term_node

_MARK = "provisa:float"


@pytest.fixture
def terms():
    lm = CypherLabelMap(nodes={"GlossaryTerm": _term_node()}, relationships={})
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS provisa_admin")
    con.execute("CREATE SCHEMA provisa_admin.public")
    con.execute("CREATE TABLE provisa_admin.public.glossary_terms (id INTEGER, name VARCHAR)")
    con.execute("INSERT INTO provisa_admin.public.glossary_terms VALUES (1, 'NaN')")
    return lm, con


def _raw(terms, cypher: str) -> list[dict]:
    """The engine's rows, as DuckDB answers the statement."""
    lm, con = terms
    cursor = con.execute(transpile_to_duckdb(_semantic(lm, cypher), generated=True))
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _answered(terms, cypher: str) -> list[dict]:
    """The rows as a Cypher surface reads them, before it writes them."""
    lm, _ = terms
    _, _, graph_vars = cypher_to_sql(parse_cypher(cypher), lm, {})
    return assemble_rows(_raw(terms, cypher), graph_vars)


def _decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def test_each_float_json_has_no_form_for_is_written_marked_in_a_map(terms):
    ((m,),) = [tuple(r.values()) for r in _raw(terms, _FLOATS)]
    assert {k: _decoded(v) for k, v in m.items()} == {
        "a": {_MARK: "nan"},
        "b": {_MARK: "inf"},
        "c": {_MARK: "-inf"},
        "d": 1.5,
        "e": {_MARK: "nan"},
        "f": {"g": {_MARK: "nan"}},
    }


_FLOATS = (
    "MATCH (t:GlossaryTerm) RETURN {a: 0.0 / 0, b: 1.0 / 0, c: -1.0 / 0, d: t.id * 1.5, "
    "e: toFloat(t.id) * 0.0 / 0, f: {g: 0.0 / 0}} AS m"
)


def test_the_answer_reads_each_back_as_the_float_it_is(terms):
    ((m,),) = [tuple(r.values()) for r in _answered(terms, _FLOATS)]
    assert math.isnan(m["a"]) and math.isnan(m["e"]) and math.isnan(m["f"]["g"]), m
    assert (m["b"], m["c"], m["d"]) == (math.inf, -math.inf, 1.5), m
    assert non_finite(_answered(terms, _FLOATS), NumberTexts()) == ("m", "NaN")


def test_a_list_nested_past_its_depth_holds_it_marked(terms):
    cypher = "RETURN [[[[[[[[[0.0 / 0, 1]]]]]]]]] AS l"
    ((raw,),) = [tuple(r.values()) for r in _raw(terms, cypher)]
    assert _MARK in raw, raw
    ((answered,),) = [tuple(r.values()) for r in _answered(terms, cypher)]
    inner = answered
    for _ in range(8):
        (inner,) = inner
    assert math.isnan(inner[0]) and inner[1] == 1, answered
    assert non_finite(_answered(terms, cypher), NumberTexts()) == ("l", "NaN")


def test_a_list_of_floats_inside_a_map_holds_each_marked(terms):
    cypher = "MATCH (t:GlossaryTerm) RETURN {a: [t.id * 1.5, 0.0 / 0, 1.0 / 0]} AS m"
    ((m,),) = [tuple(r.values()) for r in _raw(terms, cypher)]
    assert _decoded(m["a"]) == [1.5, {_MARK: "nan"}, {_MARK: "inf"}], m
    ((m,),) = [tuple(r.values()) for r in _answered(terms, cypher)]
    assert m["a"][0] == 1.5 and math.isnan(m["a"][1]) and m["a"][2] == math.inf, m


def test_a_text_that_reads_nan_is_a_text(terms):
    cypher = "MATCH (t:GlossaryTerm) RETURN {a: t.name, b: 'Infinity'} AS m"
    assert _answered(terms, cypher) == [{"m": {"a": "NaN", "b": "Infinity"}}]
    assert non_finite(_answered(terms, cypher), NumberTexts()) is None


def test_a_float_of_a_map_not_returned_is_refused_by_nothing(terms):
    cypher = "WITH {a: 0.0 / 0, b: 1} AS m RETURN m.b AS v"
    assert _answered(terms, cypher) == [{"v": 1}]
    assert non_finite(_answered(terms, cypher), NumberTexts()) is None


def test_a_value_that_is_never_a_float_is_written_as_it_was(terms):
    lm, _ = terms
    sql = _semantic(lm, "MATCH (t:GlossaryTerm) RETURN {a: t.name, b: t.id, c: 1.5} AS m")
    assert _MARK not in sql, sql


@pytest.mark.parametrize("dialect", ["postgres", "trino"])
def test_postgresql_and_trino_write_it_marked_too(terms, dialect):
    lm, _ = terms
    sql = transpile(_semantic(lm, _FLOATS), dialect, generated=True)
    # Each of the six floats, as each of the three marks.
    assert sql.count(_MARK) == 6 * 3
