# Copyright (c) 2026 Kenneth Stott
# Canary: eb675318-deac-4ed7-baba-d76f920d474c
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A large sorted Cypher export over Arrow Flight finishes with Provisa held to a small memory
limit (REQ-1204, REQ-145).

The order is one no index of the source answers, so the database sorts, and spills. A server is
held to a limit well below the size of the answer, over a table of one size and of four times it,
read live from PostgreSQL and from the DuckDB copy, by a role with a row rule and a mask: every
row arrives once and in order, and the most the server holds is the same for both sizes."""

from __future__ import annotations

import os

import pytest

from tests.integration.cypher_export_harness import DUCKDB_LIMIT, export, flight_read

pytestmark = [pytest.mark.integration]

_PG = (os.environ.get("PG_HOST", "localhost"), int(os.environ.get("PG_PORT", "5432")))
_MB = 1024 * 1024
_ROWS = 400_000
_WIDTH = 1280  # bytes a row: the smaller size is already more than the engine may hold
#: What the server may hold over what it held before the export, its engine's own cap aside.
_LIMIT = 320 * _MB
#: How far the peaks of the two sizes may stand apart: an allocator's slack, not the rows.
_MARGIN = 96 * _MB


@pytest.mark.parametrize(
    ("copied", "route"), [(False, "direct"), (True, "engine")], ids=["postgresql", "duckdb-copy"]
)
def test_a_sorted_export_is_held_to_a_memory_limit_whatever_its_size(copied, route):
    small, large = (
        export(_PG, rows, width=_WIDTH, copied=copied, limit=_LIMIT, read=flight_read)
        for rows in (_ROWS, 4 * _ROWS)
    )
    print(small, large, sep="\n")
    for done in (small, large):
        assert done.route == route
        assert done.spilled, "the database sorted in memory: the export is too small to tell"
        assert done.audited_rows == done.rows
    assert large.answer_bytes > 2 * (_LIMIT + DUCKDB_LIMIT * copied), (
        "the limit is not below the size of the answer"
    )
    assert large.peak_growth - small.peak_growth < _MARGIN, (
        f"{small.peak_growth // _MB} MB held for {small.rows} rows, "
        f"{large.peak_growth // _MB} MB for {large.rows}"
    )
