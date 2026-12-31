# Copyright (c) 2026 Kenneth Stott
# Canary: 17749153-0cb1-48dc-9d82-fad8c64dac96
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a statement reads as a field of a value, ``(value).name``, and whether the value has one
(REQ-870). PostgreSQL reads a name that is no field of the value as the call ``name(value)``, so
the value is found here -- a relation's row, a column, a record the statement makes -- and a name
it is not known to have is a function's.

A column that holds fields of its own (JSON, or a type the model does not know) is read by any
name: the model does not record them."""

# Requirements: REQ-870

from __future__ import annotations

import enum
import functools
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import sqlglot.expressions as exp

from provisa.compiler import temp_tables
from provisa.compiler.cte_utils import (
    cte_in_scope,
    folded_identifier,
    relations_starred,
)
from provisa.compiler.name_binding import rows_shown
from provisa.compiler.relation_columns import RegisteredColumns, columns_given
from provisa.transpiler.node_names import pg_call_name

#: The fields of an anonymous record, ``(ROW(1, 2)).f1``.
_RECORD_FIELD = re.compile(r"f[0-9]+")


@dataclass(frozen=True)
class Model:
    """What the model says of the tables a statement names. ``columns``: a table's columns, None
    for one not registered; ``structured``: whether a table's column, by a name it is read by in
    lower case, may hold fields of its own."""

    columns: RegisteredColumns
    structured: Callable[[exp.Table, str], bool]


#: The model a statement of the system catalog reads: none of its tables.
NO_MODEL = Model(lambda table: None, lambda table, name: False)


def fields_not_had(tree: exp.Expr, model: Callable[[], Model]) -> list[str]:
    """The name of each ``(value).name`` in the statement ``tree`` that is no field of its value.
    ``model`` is asked for only where the statement reads a field."""
    read = list(fields_read(tree))
    if not read:
        return []
    values = _Values(model(), rows_shown(tree))
    return [
        dot.expression.name
        for dot in read
        if values.field(values.kind(dot.this, frozenset()), dot.expression.name.lower()) is None
    ]


def fields_read(tree: exp.Expr) -> Iterator[exp.Dot]:
    """Each ``(value).name`` in ``tree``: a name after a path of names alone is a column's."""
    for dot in tree.find_all(exp.Dot):
        if not isinstance(dot.expression, exp.Identifier):
            continue
        held = dot.this
        while isinstance(held, exp.Dot):
            held = held.this
        if not isinstance(held, (exp.Identifier, exp.Column, exp.Var)):
            yield dot


@functools.cache
def catalog_fields() -> dict[str, frozenset[str]]:
    """The columns of each system relation, and the output fields of each function PostgreSQL
    ships, by its name."""
    from provisa.pgcatalog_core.pg17 import RELATIONS  # noqa: PLC0415
    from provisa.pgcatalog_core.pg17_procs import PROCS  # noqa: PLC0415

    fields = {relation: {c[0] for c in columns} for (_, relation), columns in RELATIONS.items()}
    for proc in PROCS:
        modes, names = proc[20], proc[21]
        if modes and names:
            out = {n for n, m in zip(names, modes, strict=True) if m in "obt"}
            fields.setdefault(proc[1], set()).update(out)
    return {name: frozenset(held) for name, held in fields.items()}


@dataclass(frozen=True)
class _Row:
    """The row of a relation."""

    relation: exp.Expr
    seen: frozenset[int]


@dataclass(frozen=True)
class _Record:
    """A record with the fields ``named``, each with the value given it, None where none is
    written."""

    named: Mapping[str, exp.Expr | None]
    seen: frozenset[int]


class _Kind(enum.Enum):
    OPEN = "fields the model does not record"
    PLAIN = "no fields"


#: What a value is, as far as its fields go.
_Of = _Row | _Record | _Kind


@dataclass(frozen=True)
class _Values:
    """The values of one statement. ``shown``: the relations each of its columns may read
    (``name_binding.rows_shown``). ``seen``, in each method: the CTEs being read, so that a
    recursive one is read once. A column of a relation is told by its name, or by its place where
    an alias's column list names it."""

    model: Model
    shown: Mapping[int, list[tuple[str, exp.Expr]]]

    def _named(self, column: exp.Column, said: exp.Expr) -> exp.Expr | None:
        """The nearest relation ``column`` is shown by the name ``said``."""
        name = folded_identifier(said)
        return next((node for by, node in self.shown[id(column)] if by == name), None)

    def field(self, of: _Of, name: str) -> _Of | None:
        """The field ``name``, in lower case, of a value; None where it has none."""
        if of is _Kind.OPEN:
            return of
        if isinstance(of, _Record):
            if name not in of.named:
                return None
            value = of.named[name]
            return _Kind.PLAIN if value is None else self.kind(value, of.seen)
        if isinstance(of, _Row) and self._row_has(of.relation, name):
            return self._column(of.relation, name, of.seen)
        return None

    def kind(self, value: exp.Expr, seen: frozenset[int]) -> _Of:
        """What ``value`` is."""
        while isinstance(value, (exp.Paren, exp.Bracket, exp.Alias)):
            value = value.this  # an element of an array is read as the array is
        if isinstance(value, exp.Column):
            return self._read(value, seen)
        if isinstance(value, exp.Dot):
            if isinstance(value.expression, exp.Func):
                return self.kind(value.expression, seen)  # pg_catalog.f(x)
            field = self.field(self.kind(value.this, seen), value.expression.name.lower())
            return _Kind.PLAIN if field is None else field
        if isinstance(value, (exp.Subquery, exp.Select)):
            select = value.this if isinstance(value, exp.Subquery) else value
            made = select.expressions if isinstance(select, exp.Select) else []
            return self.kind(made[0], seen) if len(made) == 1 else _Kind.PLAIN
        if isinstance(value, (exp.Max, exp.Min, exp.AnyValue, exp.ArgMax, exp.ArgMin, exp.Nullif)):
            return self.kind(value.this, seen)
        if isinstance(value, exp.Array):
            return self._one_of(value.expressions, seen)
        if isinstance(value, exp.Coalesce):
            return self._one_of([value.this, *value.expressions], seen)
        if isinstance(value, exp.Case):
            answers = [*(i.args.get("true") for i in value.args["ifs"]), value.args.get("default")]
            return self._one_of([a for a in answers if a is not None], seen)
        if isinstance(value, exp.Cast):
            fields = {d.name.lower(): None for d in value.to.find_all(exp.ColumnDef)}
            return _Record(fields, seen) if fields else _Kind.PLAIN
        if isinstance(value, exp.Func):
            return self._made(value, seen)
        return _Kind.PLAIN

    def _one_of(self, values: list[exp.Expr], seen: frozenset[int]) -> _Of:
        """What values of one type are: what the first that says so is."""
        kinds = (self.kind(v, seen) for v in values)
        return next((k for k in kinds if k is not _Kind.PLAIN), _Kind.PLAIN)

    @staticmethod
    def _made(call: exp.Func, seen: frozenset[int]) -> _Of:
        """What ``call`` makes: a record of the fields it names, or PostgreSQL does."""
        named: dict[str, exp.Expr | None] = {
            item.this.name.lower(): item.expression
            for item in call.expressions
            if isinstance(item, (exp.PropertyEQ, exp.Kwarg))
        }
        called = pg_call_name(call).lower()
        if called == "row":
            named |= {f"f{at}": item for at, item in enumerate(call.expressions, 1)}
        if not named:
            named = dict.fromkeys(catalog_fields().get(called, frozenset()))
        return _Record(named, seen) if named else _Kind.PLAIN

    def _read(self, column: exp.Column, seen: frozenset[int]) -> _Of:
        """What ``column`` reads: a column, or the row of a relation it names."""
        name = column.name.lower()
        if column.args.get("table") is not None:
            relation = self._named(column, column.args["table"])
            if relation is not None:
                return self._column(relation, name, seen)
            # (addr.geo).lat: a field of the column addr
            of = self._bare(column, column.args["table"], seen)
            field = None if of is None else self.field(of, name)
            return _Kind.PLAIN if field is None else field
        of = self._bare(column, column.this, seen)
        return _Kind.PLAIN if of is None else of

    def _bare(self, column: exp.Column, said: exp.Expr, seen: frozenset[int]) -> _Of | None:
        """What the name ``said`` alone reads where ``column`` stands: a column of the nearest
        relation that has one, else a relation's row."""
        name = said.name.lower()
        for _, relation in self.shown[id(column)]:
            if self._has_column(relation, name):
                return self._column(relation, name, seen)
        row = self._named(column, said)
        return None if row is None else _Row(row, seen)

    def _has_column(self, relation: exp.Expr, name: str) -> bool:
        """Whether ``relation`` has a column ``name``; one not served is judged by its own rule
        (V003)."""
        given = columns_given(relation, self.model.columns)
        return given.has_name(name, any_case=True) is True or name in given.other

    def _row_has(self, relation: exp.Expr, name: str) -> bool:
        if self._has_column(relation, name):
            return True
        body = relation.this
        if isinstance(relation, exp.Table) and isinstance(body, exp.Identifier):
            in_catalog = name in catalog_fields().get(relation.name.lower(), frozenset())
            return in_catalog and cte_in_scope(relation) is None
        made = self._made(body, frozenset()) if isinstance(body, exp.Func) else None
        return isinstance(made, _Record) and name in made.named

    def _column(self, relation: exp.Expr, column: str | int, seen: frozenset[int]) -> _Of:
        """What the column ``column`` of ``relation`` is."""
        alias = relation.args.get("alias")
        listed = alias.args.get("columns") if isinstance(alias, exp.TableAlias) else None
        names = [c.name.lower() for c in listed or ()]
        if column in names:
            column = names.index(str(column))
        if isinstance(relation, exp.Table) and isinstance(relation.this, exp.Identifier):
            cte = cte_in_scope(relation)
            if cte is not None:
                return (
                    _Kind.PLAIN if id(cte) in seen else self._column(cte, column, seen | {id(cte)})
                )
            return self._stored(relation, column)
        if isinstance(relation, (exp.Subquery, exp.CTE)) or (
            isinstance(relation, exp.Lateral) and isinstance(relation.this, exp.Subquery)
        ):
            return self._output(relation.this, column, seen)
        body = relation.this if isinstance(relation, (exp.Table, exp.Lateral)) else relation
        if isinstance(body, exp.Unnest):
            return self._one_of(body.expressions, seen)
        return _Kind.PLAIN

    def _stored(self, table: exp.Table, column: str | int) -> _Of:
        given = self.model.columns(table)
        if given is None:
            # Not registered: the statement is refused for reading it (V006). The session's own
            # table is not, and the model says nothing of it.
            refused = self.model is not NO_MODEL and table.name not in temp_tables.names()
            return _Kind.OPEN if refused else _Kind.PLAIN
        if isinstance(column, int):
            held = given.named[column] if column < len(given.named) else frozenset[str]()
        else:
            held = frozenset({column})
        open_ = any(self.model.structured(table, name.lower()) for name in held)
        return _Kind.OPEN if open_ else _Kind.PLAIN

    def _output(self, query: exp.Expr, column: str | int, seen: frozenset[int]) -> _Of:
        """What the output ``column`` of ``query`` is."""
        while isinstance(query, (exp.SetOperation, exp.Subquery)):
            query = query.this
        if not isinstance(query, exp.Select):
            return _Kind.PLAIN
        for at, item in enumerate(query.expressions):
            if isinstance(item, exp.Star):
                starred = relations_starred(query)
            elif isinstance(item, exp.Column) and item.is_star:
                one = self._named(item, item.args["table"])
                starred = [] if one is None else [one]
            elif column == at or item.alias_or_name.lower() == column:
                return self.kind(item, seen)
            else:
                continue
            if isinstance(column, int):
                return _Kind.PLAIN  # its place past a star is not counted
            for relation in starred:
                if self._has_column(relation, column):
                    return self._column(relation, column, seen)
        return _Kind.PLAIN
