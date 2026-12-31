# Copyright (c) 2026 Kenneth Stott
# Canary: 1b8d6929-8667-471b-9d68-bf7acc941b2a
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A governed Cypher read answered as columns (REQ-2448): what a projection is made from. A column of
node ids is an array of their numbers, one of texts an array of positions in its distinct texts:
of a read of millions of relationships no row is held, and each node is numbered once.

:func:`answered` is a read's, from the engine's Arrow table or its cursor's batches as they come;
:func:`of_rows` that of a read answered as rows (one that returns nodes or relationships, whose
values only the row path builds).
"""

# Requirements: REQ-2448, REQ-394

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from provisa.executor.result import ArrowResult
from provisa.gql.assembler import answered_columns, take_overrun, to_serializable
from provisa.gql.translator_types import CUT_COLUMN
from provisa.graph_analytics import node_numbers

if TYPE_CHECKING:
    from provisa.api.rest.cypher_plan import CypherTranslation

#: The nodes numbered in one statement: registering more at once holds the request's thread, and
#: its transaction, longer.
_NUMBERED_AT_ONCE = 10_000
#: The rows of a result read whole made columns at a time.
_ROWS = 65_536
#: Where a text column holds null.
NO_TEXT = -1


@dataclass(frozen=True)
class Texts:
    """A column of texts: the distinct ones, and which each row holds (:data:`NO_TEXT`: null)."""

    distinct: list[str]
    of: np.ndarray

    def values(self) -> list[str | None]:
        named = [*self.distinct, None]  # NO_TEXT, -1, is the last
        return [named[i] for i in self.of.tolist()]


@dataclass(frozen=True)
class Columns:
    """A read's answer, by column. Of each: an array of node ids, its texts, an Arrow array of
    numbers, or its values."""

    names: list[str]
    count: int
    held: dict[str, np.ndarray | Texts | pa.Array | list[Any]]

    def values(self, name: str) -> list[Any]:
        held = self.held[name]
        if isinstance(held, Texts):
            return held.values()
        if isinstance(held, np.ndarray):
            return [node_numbers.NodeId(i) for i in held.tolist()]
        return held if isinstance(held, list) else held.to_pylist()


@dataclass
class Reading:
    """What the reads of one projection share: the number of each node they have met."""

    numbers: dict[str, int] = field(default_factory=dict)

    async def number(self, state: Any, identities: Iterable[str]) -> dict[str, int]:
        new = sorted(set(identities) - self.numbers.keys())
        for at in range(0, len(new), _NUMBERED_AT_ONCE):
            some = new[at : at + _NUMBERED_AT_ONCE]
            self.numbers |= await node_numbers.numbers_of(state, some)
        return self.numbers


def of_rows(names: list[str], rows: Sequence[Sequence[Any]]) -> Columns:
    """The answer of a read that gave ``rows``, each value as the row path leaves it."""
    held = dict(zip(names, map(list, zip(*rows)))) if rows else {name: [] for name in names}
    return Columns(names, len(rows), held)


class _Column:
    """One column as its batches come: texts by their position among the distinct ones while each
    batch is texts, numbers as the Arrow they come in, any other as its values."""

    def __init__(self) -> None:
        self.places: dict[str, int] = {}
        self.parts: list[np.ndarray] = []
        self.numbers: list[pa.Array] = []
        self.values: list[Any] | None = None

    def add(self, values: Sequence[Any]) -> None:
        if self.values is None:
            try:
                self._add_texts(pa.array(values, type=pa.string()))
                return
            except (pa.ArrowTypeError, pa.ArrowInvalid, TypeError):
                pass  # not texts: held as they are
        self._as_values().extend(values)

    def add_arrow(self, array: pa.Array, values: Any) -> None:
        """``array``, whose values as rows hold them ``values()`` gives."""
        if self.values is None and not self.numbers and _is_text(array.type):
            self._add_texts(array)
        elif self.values is None and not self.parts and _is_number(array.type):
            self.numbers.append(array)
        else:
            self._as_values().extend(values())

    def _add_texts(self, array: pa.Array) -> None:
        coded = array.dictionary_encode()
        places = [
            self.places.setdefault(text, len(self.places)) for text in coded.dictionary.to_pylist()
        ]
        of = np.asarray(coded.indices.fill_null(len(places)))
        self.parts.append(np.array([*places, NO_TEXT], dtype=np.int64)[of])

    def _as_values(self) -> list[Any]:
        if self.values is None:
            self.values = self._texts().values()
            self.values += [v for part in self.numbers for v in part.to_pylist()]
            self.parts, self.numbers = [], []
        return self.values

    def _texts(self) -> Texts:
        of = np.concatenate(self.parts) if self.parts else np.array([], dtype=np.int64)
        return Texts(list(self.places), of)

    def held(self) -> Texts | pa.Array | list[Any]:
        if self.values is not None:
            return self.values
        if self.numbers:
            return pa.concat_arrays(self.numbers)
        return self._texts()


def _is_text(kind: pa.DataType) -> bool:
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _is_number(kind: pa.DataType) -> bool:
    """Whether every value of ``kind`` is one of a projection's own numbers as it is."""
    return (
        pa.types.is_signed_integer(kind)
        or pa.types.is_uint8(kind)
        or pa.types.is_uint16(kind)
        or pa.types.is_uint32(kind)
        or pa.types.is_float64(kind)
    )


class _Gathering:
    """The columns of a read, its batches given one by one."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)
        self.columns = [_Column() for _ in self.names]
        self.count = 0

    def rows(self, batch: Sequence[tuple]) -> None:
        self.count += len(batch)
        for column, values in zip(self.columns, zip(*batch)):
            column.add(values)

    def table(self, result: ArrowResult) -> None:
        table = result.table
        self.count += table.num_rows
        for i, column in enumerate(self.columns):
            for batch in table.select([i]).to_batches():

                def values(batch: Any = batch) -> list[Any]:
                    return [row[0] for row in result.rows_of(pa.Table.from_batches([batch]))]

                column.add_arrow(batch.column(0), values)

    async def finished(self, state: Any, ids: frozenset[str], reading: Reading) -> Columns:
        held = {}
        for name, column in zip(self.names, self.columns):
            value = await asyncio.to_thread(column.held)
            if name.lower() == CUT_COLUMN:
                cut = Columns([name], self.count, {name: value}).values(name)
                # Refuses a walk that reached the depth limit, as every Cypher read does.
                take_overrun([{name: v} for v in cut])
                continue
            held[name] = value if name not in ids else await _numbered(state, value, reading)
        return Columns(answered_columns(self.names), self.count, held)


async def _numbered(state: Any, column: Any, reading: Reading) -> np.ndarray | list[Any]:
    """A column of node ids as the numbers of the nodes; its values, each id a number the row path
    would give, where it holds anything else beside them."""
    if not isinstance(column, Texts):
        values = column.to_pylist() if isinstance(column, pa.Array) else column
        rows = await node_numbers.numbered([{"id": v} for v in values], frozenset({"id"}), state)
        return [row["id"] for row in rows]
    mark = node_numbers.MARK
    if not all(text.startswith(mark) for text in column.distinct) or (column.of == NO_TEXT).any():
        rows = [{"id": text} for text in [*column.distinct, None]]
        rows = await node_numbers.numbered(rows, frozenset({"id"}), state)
        return [rows[i]["id"] for i in column.of.tolist()]
    identities = [text[len(mark) :] for text in column.distinct]
    numbers = await reading.number(state, identities)
    return np.array([numbers[i] for i in identities], dtype=np.int64)[column.of]


def plain_value(value: Any) -> Any:
    """``value`` of a column as the row path leaves it."""
    return to_serializable(value, keep_values=True)


async def answered(
    plan: Any, state: Any, translation: CypherTranslation, reading: Reading
) -> Columns:
    """The answer of ``plan``, a governed Cypher read's that returns no node or relationship
    itself (``translation.graph_vars`` is empty)."""
    from provisa.bolt.answer import _reads_batches  # pyright: ignore[reportPrivateUsage]
    from provisa.pgwire._pipeline import _execute_plan  # pyright: ignore[reportPrivateUsage]

    if _reads_batches(plan, state):
        found = await _from_cursor(plan, state)
    else:
        result = await _execute_plan(plan)
        assert result.redirect is None, "a projection's read is answered inline"
        found = await asyncio.to_thread(_whole, result)
    return await found.finished(state, translation.node_ids, reading)


def _whole(result: Any) -> _Gathering:
    found = _Gathering(result.column_names)
    if isinstance(result, ArrowResult) and result.table is not None:
        found.table(result)
    else:
        for batch in result.batches(_ROWS):
            found.rows(batch)
    return found


async def _from_cursor(plan: Any, state: Any) -> _Gathering:
    """The columns of ``plan``'s cursor, taken to its end batch by batch, the read recorded as
    ``answer._from_cursor`` records one."""
    from provisa.audit.pipeline import failed_status
    from provisa.bolt.answer import (  # pyright: ignore[reportPrivateUsage]
        _at_offsets,
        _holds_an_instant,
        _kinds,
    )
    from provisa.executor.plan_stats import record_plan_execution
    from provisa.otel_compat import annotate_request
    from provisa.pgwire._pipeline import finalize_audit, open_plan_rows
    from provisa.transpiler.router import Route

    started = time.perf_counter()
    try:
        if plan.route == Route.DIRECT:
            plan.read_live()  # the source itself answers: a live read, whatever is replicated
        rows = await open_plan_rows(plan, state)
        found = _Gathering(rows.column_names)
        # The engine's instants at their offsets, as the row path has them.
        zoned = plan.route != Route.DIRECT and _holds_an_instant(_kinds(rows.column_types))

        def gather(batch: Sequence[tuple]) -> None:
            found.rows(_at_offsets(batch) if zoned else batch)

        async with contextlib.aclosing(rows.batches):  # pyright: ignore[reportArgumentType]
            async for batch in rows.batches:
                await asyncio.to_thread(gather, batch)
    except BaseException as exc:
        if isinstance(exc, Exception) or plan.audit.start is not None:
            await finalize_audit(plan, failed_status(exc), state)
        raise
    annotate_request(db__row_count=found.count)  # REQ-1910
    elapsed_ms = (time.perf_counter() - started) * 1000
    record_plan_execution(plan, state, rows=found.count, elapsed_ms=elapsed_ms)
    return found
