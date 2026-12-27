# Copyright (c) 2026 Kenneth Stott
# Canary: 3b7e1c55-9a2d-4f08-b6e4-1d8c0f27a913
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2448, REQ-2446: a literal list of scalars parses in time that grows with its length by a
small constant per element, so a session script that replays a write mode's scores (each a
statement holding the node ids and their values as literal lists) runs in time linear in its
nodes, and it parses to the tree the grammar gives any list literal."""

# Requirements: REQ-2448, REQ-2446

from __future__ import annotations

import gc
import math
import time

import pytest

from provisa.cypher.expr_parser import parse_expression
from provisa.cypher.parser import parse_cypher_statement
from provisa.gql.expr_ast import Binary, Index, ListLiteral, Literal, Parameter, Unary, Variable


def _num(v):
    return Literal(v, "number")


@pytest.mark.parametrize(
    ("text", "items"),
    [
        ("[]", []),
        ("[ ]", []),
        ("[1]", [_num(1)]),
        ("[ 0 , 1 , 2 ]", [_num(0), _num(1), _num(2)]),
        ("[1, -2, - 3]", [_num(1), Unary("-", _num(2)), Unary("-", _num(3))]),
        (
            "[3.5, .5, 1e3, 1.5E-3, 0x1F, 0o17]",
            [_num(3.5), _num(0.5), _num(1000.0), _num(0.0015), _num(31), _num(15)],
        ),
        (
            r"['a\'b]', " + '"c,d", ' + r"'\u00e9', 'x\ny']",
            [
                Literal("a'b]", "string"),
                Literal("c,d", "string"),
                Literal("é", "string"),
                Literal("x\ny", "string"),
            ],
        ),
        (
            "[true, FALSE, null, Null]",
            [
                Literal(True, "boolean"),
                Literal(False, "boolean"),
                Literal(None, "null"),
                Literal(None, "null"),
            ],
        ),
    ],
)
def test_a_list_of_scalars_parses_to_its_literals(text, items):
    assert parse_expression(text) == ListLiteral(items)


def test_a_list_of_scalars_is_indexed_as_any_list():
    assert parse_expression("[10, 20][i]") == Index(
        ListLiteral([_num(10), _num(20)]), Variable("i")
    )


@pytest.mark.parametrize(
    ("text", "items"),
    [
        ("[1 + 2]", [Binary("+", _num(1), _num(2))]),
        ("[a, 1]", [Variable("a"), _num(1)]),
        ("[1, a]", [_num(1), Variable("a")]),
        ("[[1], [2]]", [ListLiteral([_num(1)]), ListLiteral([_num(2)])]),
        ("[1, $p]", [_num(1), Parameter("p")]),
    ],
)
def test_a_list_holding_more_than_scalars_parses_as_any_list(text, items):
    assert parse_expression(text) == ListLiteral(items)


def _replayed(n: int) -> str:
    """The statement a session script holds for ``n`` nodes written by gds.<algorithm>.write."""
    ids = "[" + ", ".join(str(1000 + i) for i in range(n)) + "]"
    values = "[" + ", ".join(repr(0.15 + i / 7) for i in range(n)) + "]"
    return (
        f"UNWIND range(0, size({ids}) - 1) AS i MATCH (n:Pet) "
        f"WHERE id(n) IN {ids} AND id(n) = {ids}[i] SET n.score = {values}[i]"
    )


def _parse_seconds(n: int) -> float:
    """The least CPU time of three parses by this thread: the parser's work, not the wall clock,
    which counts what other test workers on a shared runner take from it, nor a full collection
    of the objects every earlier test in the process left alive, which is frozen out of it (the
    proportion failed in Unit run 52073640475 at 33 times, the long parse paying for a collection
    the short one did not)."""
    statement = _replayed(n)
    least = math.inf
    for _ in range(3):
        start = time.thread_time()
        parse_cypher_statement(statement)
        least = min(least, time.thread_time() - start)
    return least


def test_a_long_literal_list_parses_in_time_linear_in_its_length():
    _parse_seconds(10)  # the grammar's first use
    gc.collect()
    gc.freeze()
    try:
        short, long = _parse_seconds(300), _parse_seconds(3000)
    finally:
        gc.unfreeze()
    # Four lists of n elements: linear growth makes the long one about 10 times the short one.
    assert long < 25 * max(short, 0.001)
    assert long / (4 * 3000) < 0.00025  # under a quarter of a millisecond an element
