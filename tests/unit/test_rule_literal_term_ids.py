# Copyright (c) 2026 Kenneth Stott
# Canary: 8e41c2a7-5d93-4f06-b1e8-3a7c90d2f6b4
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-1893, REQ-2401: a row rule on an ontology table read at an instant compares that instant's
ids with nothing numbered otherwise: a constant, a value it reads from an ordinary table, or the
ontology as it is now. Each commit numbers its rows for itself, so such a read is refused by the
table the statement names. A rule comparing names, or ids of the one instant, is answered.

Live, term 2 is "alpha"; in the commit, term 2 is "zeta". The book holds id 2."""

# Requirements: REQ-1893, REQ-2401

from __future__ import annotations

import pytest

from tests.unit.test_history_view_rights import model  # noqa: F401
from tests.unit.test_row_rules_read_now import (  # noqa: F401
    _REFS,
    REFS,
    _default,
    commit,  # noqa: F811
    stand,  # noqa: F811
)

pytestmark = pytest.mark.unit

_REFUSED = "ontology._term_refs: as_of is not read here"

_SHAPES = (
    _REFS,
    f"SELECT c.column_name FROM ({_REFS}) AS c",
    f"WITH c AS ({_REFS}) SELECT c.column_name FROM c",
    f"{_REFS} UNION ALL SELECT p.name FROM sales.people AS p",
)


def _book(stood) -> None:
    stood.con.execute("INSERT INTO pg.public.book VALUES (2, 'b', 'r')")


_ALPHA, _ZETA = [("alpha",)], [("zeta",)]


@pytest.mark.parametrize("glossary", ["read", "kept"])
@pytest.mark.parametrize(
    ("rule", "now"),
    [
        ("term_id = 2", _ALPHA),
        ("2 = term_id", _ALPHA),
        ("term_id IN (2, 3)", _ALPHA),
        ("term_id BETWEEN 2 AND 3", _ALPHA),
        ("NOT term_id <> 2", _ALPHA),
        ("CAST(term_id AS VARCHAR) = '2'", _ALPHA),
        ("COALESCE(term_id, 0) = 2 OR column_name = 'none'", _ALPHA),
        ("term_id = 2 AND column_name <> 'none'", _ALPHA),
        ("(term_id = 2)", _ALPHA),
        ("CASE 2 WHEN term_id THEN TRUE ELSE FALSE END", _ALPHA),
        ("term_id IN (SELECT b.id FROM sales.book AS b)", _ALPHA),
        ("term_id = (SELECT MAX(b.id) FROM sales.book AS b)", _ALPHA),
        ("EXISTS (SELECT 1 FROM sales.book AS b WHERE b.id = term_id)", _ALPHA),
        ("term_id = ANY (SELECT b.id FROM sales.book AS b)", _ALPHA),
        ("2 IN (SELECT term_id FROM sales.book AS b)", _ALPHA),
        ("1 IN (SELECT term_id FROM ontology._terms AS t WHERE t.status = 'approved')", _ZETA),
        (
            "term_id IN (SELECT a.id FROM sales.approved AS a) AND column_name <> 'none'",
            _ZETA,
        ),
    ],
)
async def test_an_instants_ids_compared_with_ids_numbered_otherwise_are_refused(
    stand,  # noqa: F811
    commit,  # noqa: F811
    rule,
    now,
    glossary,
):
    stood = stand("versioned", on=REFS, rule=rule, glossary=glossary, book=True)
    _book(stood)
    assert await stood.rows("compiled", _REFS) == now
    for sql in _SHAPES:
        with pytest.raises(ValueError, match=_REFUSED) as no:
            await stood.rows("compiled", sql, _default("as_of"))
        assert "book" not in str(no.value) and "_terms" not in str(no.value)


async def test_a_statements_own_comparison_of_an_instants_ids_is_answered(
    stand,  # noqa: F811
    commit,  # noqa: F811
):
    """Only what a rule compares is judged: the client's constant is of the instant it reads."""
    stood = stand("versioned", on=REFS, rule="column_name <> 'none'", glossary="read")
    sql = f"{_REFS} WHERE r.term_id = 2"
    assert await stood.rows("compiled", sql) == _ALPHA
    assert await stood.rows("compiled", sql, _default("as_of")) == _ZETA


@pytest.mark.parametrize(
    ("rule", "now", "then"),
    [
        ("column_name = 'zeta'", [("zeta",)], [("zeta",)]),
        ("column_name IN (SELECT b.name FROM sales.book AS b)", [], []),
        ("term_id IS NOT NULL", [("alpha",), ("zeta",)], [("alpha",), ("zeta",)]),
        ("id = term_id", [("alpha",), ("zeta",)], [("alpha",), ("zeta",)]),
    ],
)
async def test_a_rule_comparing_names_or_one_instants_ids_is_answered(
    stand,  # noqa: F811
    commit,  # noqa: F811
    rule,
    now,
    then,
):
    stood = stand("versioned", on=REFS, rule=rule, glossary="read", book=True)
    _book(stood)
    assert await stood.rows("compiled", _REFS) == now
    assert await stood.rows("compiled", _REFS, _default("as_of")) == then


async def test_another_tables_rule_comparing_a_constant_is_answered_beside_an_instant(
    stand,  # noqa: F811
    commit,  # noqa: F811
):
    """The rule compares the people's ids, which no commit numbers."""
    stood = stand("versioned", rule="id = 7", glossary="read")
    sql = f"{_REFS} UNION ALL SELECT p.name FROM sales.people AS p"
    read = await stood.rows("compiled", sql, _default("as_of"))
    assert read == [("Ada",), ("alpha",), ("zeta",)]
