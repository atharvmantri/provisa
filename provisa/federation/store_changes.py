# Copyright (c) 2026 Kenneth Stott
# Canary: bf0d7849-cd96-4546-81c8-63d23b0e330b
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a write to the embedded DuckDB store changes, table by table (REQ-1901): an engine's copy of a
store table is made again only when that table was written since."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import sqlglot.expressions as exp

StoreCanary = int

#: The most tables a store's changes are told apart for. A statement's own cache tables each have a
#: name of their own, so the record would grow for as long as the store lives; past this it starts
#: again, and every copy is made once more.
_MAX_TABLES_TOLD = 4096


@dataclass(frozen=True)
class StoreChanges:
    """When each table of a store last changed (REQ-1901), in the store's own count of its writes:
    ``generation`` is the count now, ``tables`` the count at each table's last write, by
    ``schema.table``, and ``every`` the count at the last write that said no table -- what a table
    not in ``tables`` last changed at. The count starts at the time of the store's first write, so
    a store made anew at the same path is always ahead of a copy of the one it replaced."""

    generation: StoreCanary = 0
    every: StoreCanary = 0
    tables: dict[str, StoreCanary] = field(default_factory=dict)

    @staticmethod
    def key(schema: str, table: str) -> str:
        """DuckDB's names are one whatever their case."""
        return json.dumps([schema.lower(), table.lower()])

    def after(self, written: Written) -> "StoreChanges":
        if not self.generation:
            start = time.time_ns()
            return StoreChanges(start, start, {})
        now = self.generation + 1
        tables = self.tables | {self.key(*t): now for t in written.tables}
        if written.every or len(tables) > _MAX_TABLES_TOLD:
            return StoreChanges(now, now, {})
        return StoreChanges(now, self.every, tables)

    def holds(self, schema: str, table: str, canary: StoreCanary) -> bool:
        """Whether a copy of the table taken at ``canary`` is what the store holds now. A count
        behind the copy's is another store's, made anew at this path."""
        changed = self.tables.get(self.key(schema, table), self.every)
        return changed <= canary <= self.generation


class Written:
    """What one store operation changes: the tables it names, or every one of them where it does
    not say (``every``). An operation that finds it changed nothing clears it."""

    def __init__(self, *tables: tuple[str, str], every: bool = False) -> None:
        self.tables: set[tuple[str, str]] = set(tables)
        self.every = every

    def __bool__(self) -> bool:
        return self.every or bool(self.tables)

    def clear(self) -> None:
        self.tables.clear()
        self.every = False


def written_by(*statements: exp.Expr) -> Written:
    """What ``statements`` change, from their trees: the table each one writes, or every table
    where one of them is of a kind that names its table otherwise (a rename writes two names)."""
    written = Written()
    for statement in statements:
        table = _target(statement)
        if table is None:
            return Written(every=True)
        written.tables.add((table.db, table.name))
    return written


def _target(statement: exp.Expr) -> exp.Table | None:
    writes_rows = isinstance(statement, (exp.Insert, exp.Update, exp.Delete, exp.Merge))
    makes_table = isinstance(statement, (exp.Create, exp.Drop)) and (
        str(statement.args.get("kind")).upper() == "TABLE"
    )
    if not (writes_rows or makes_table):
        return None
    target = statement.this
    if isinstance(target, exp.Schema):  # a table with its column list
        target = target.this
    return target if isinstance(target, exp.Table) and target.db else None


def _kinds(sql: str) -> set[str]:
    """The kinds of the statements of ``sql``, by DuckDB's own parser."""
    import duckdb

    return {statement.type.name for statement in duckdb.extract_statements(sql)}


def only_reads(sql: str) -> bool:
    return _kinds(sql) == {"SELECT"}


def changes_no_row(sql: str) -> bool:
    """DuckDB files ANALYZE, which gathers statistics, as VACUUM."""
    return _kinds(sql) <= {"SELECT", "VACUUM"}
