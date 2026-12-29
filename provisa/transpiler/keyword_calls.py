# Copyright (c) 2026 SimpleIsHard LLC
# Canary: 0c6f1b92-7d3e-4a85-9b20-e48d5a71c3f6
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""PostgreSQL's keywords that are values (``current_date``, ``localtime``, ``session_user``), each
written so that the engine can only read the keyword (REQ-039).

PostgreSQL reserves these words: no column of a table is read by one. An engine that does not
reserve a word reads it as the column of that name where a table in scope has one, though
governance read the keyword and no column. A call names no column on any engine.

DuckDB's are written by its generator (:data:`DUCKDB_TRANSFORMS`, provisa.transpiler.dialects), so
every statement is, whatever writes it. The other engines' are written by the transpiler's last
step (:func:`as_calls`)."""

# Requirements: REQ-039

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sqlglot import exp

#: Each keyword DuckDB would read as a column, by PostgreSQL's name of it, and the call with its
#: value. ``current_user`` is a call already, given here its name as a result column.
_DUCKDB_CALLS: dict[type[exp.Expr], tuple[str, str]] = {
    exp.CurrentTimestamp: ("current_timestamp", "get_current_timestamp"),
    exp.CurrentDate: ("current_date", "current_date"),
    exp.CurrentTime: ("current_time", "get_current_time"),
    exp.Localtimestamp: ("localtimestamp", "current_localtimestamp"),
    exp.Localtime: ("localtime", "current_localtime"),
    exp.CurrentUser: ("current_user", "current_user"),
    exp.SessionUser: ("session_user", "session_user"),
    exp.CurrentCatalog: ("current_catalog", "current_catalog"),
}

#: DuckDB's own macros whose bodies say a keyword bare, which it reads as a column where the macro
#: is called, each with the call its body means. ``ago`` subtracts its argument from it.
DUCKDB_MACROS_OF_KEYWORDS = {
    "user": "current_user",
    "pg_postmaster_start_time": "get_current_timestamp",
    "pg_conf_load_time": "get_current_timestamp",
    "ago": "get_current_timestamp",
}

#: What DuckDB reads its own macro through: its schemas, its catalog, and those in it.
_DUCKDB_SCHEMAS = frozenset(
    {("main",), ("pg_catalog",), ("system",), ("system", "main"), ("system", "pg_catalog")}
)


def _names(qualifier: exp.Expr) -> tuple[str, ...] | None:
    """The names of ``shop`` or ``src.shop``, in lower case; None for what is no dotted name."""
    if isinstance(qualifier, exp.Identifier):
        return (qualifier.name.lower(),)
    if isinstance(qualifier, exp.Dot):
        start, last = _names(qualifier.this), _names(qualifier.expression)
        return None if start is None or last is None else start + last
    return None


def _is_a_result(node: exp.Expr) -> bool:
    """Whether ``node`` is an unaliased result column, which an engine names by its text."""
    return isinstance(node.parent, (exp.Select, exp.Returning)) and node.arg_key == "expressions"


def _duckdb_sql(self: Any, node: exp.Expr) -> str:
    name, call = _DUCKDB_CALLS[type(node)]
    written: exp.Expr = exp.Anonymous(this=call)
    if isinstance(node, exp.CurrentDate) and node.this is not None:
        return self.currentdate_sql(node)  # of a zone: read from the CurrentTimestamp it writes
    if node.args.get("sysdate"):
        written = exp.AtTimeZone(this=written, zone=exp.Literal.string("UTC"))
    return self.sql(exp.alias_(written, name, quoted=True) if _is_a_result(node) else written)


#: The DuckDB generator's writers of the keywords.
DUCKDB_TRANSFORMS: dict[type[exp.Expr], Callable[[Any, Any], str]] = dict.fromkeys(
    _DUCKDB_CALLS, _duckdb_sql
)


def duckdb_macro_sql(self: Any, node: exp.Anonymous | exp.Dot) -> str | None:
    """A call of one of :data:`DUCKDB_MACROS_OF_KEYWORDS` written as what its body means, its
    schema with it (``pg_catalog.pg_conf_load_time()``); None for anything else, a macro of that
    name in a schema of the source's own (``shop.user()``) with it. ``a.ago()`` is read as the
    method of a value: DuckDB reads a schema ``a`` first, which the statement does not tell."""
    if node.arg_key == "expression" and isinstance(node.parent, exp.Dot):
        return None  # its qualifier was read with it, as the Dot
    called = node.expression if isinstance(node, exp.Dot) else node
    if not isinstance(called, exp.Anonymous):
        return None
    name = called.name.lower()
    call = DUCKDB_MACROS_OF_KEYWORDS.get(name)
    if call is None:
        return None
    given = called.expressions
    if isinstance(node, exp.Dot):
        if name == "ago" and not given:
            given = [node.this]  # DuckDB reads a.ago() as ago(a)
        elif _names(node.this) not in _DUCKDB_SCHEMAS:
            return None
    written: exp.Expr = exp.Anonymous(this=call, expressions=[a.copy() for a in given])
    if name == "ago" and len(given) == 1:
        (span,) = given
        if isinstance(span, (exp.Kwarg, exp.PropertyEQ)):  # ago(i := ...)
            span = span.expression
        now = exp.Anonymous(this=call)
        written = exp.paren(exp.Sub(this=now, expression=exp.cast(span.copy(), "interval")))
    return self.sql(exp.alias_(written, name, quoted=True) if _is_a_result(node) else written)


#: The keywords, each by PostgreSQL's name of it, which its result column has.
_KEYWORDS: dict[type[exp.Expr], str] = {
    **{kind: name for kind, (name, _) in _DUCKDB_CALLS.items()},
    exp.CurrentSchema: "current_schema",
}

_ANSI = frozenset(
    {
        "CURRENT_CATALOG",
        "CURRENT_DATE",
        "CURRENT_SCHEMA",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURRENT_USER",
        "LOCALTIME",
        "LOCALTIMESTAMP",
        "SESSION_USER",
    }
)
#: The words each dialect's engines reserve: a bare one is no column there. By the engine's own
#: documentation, Exasol's and SingleStore's by sqlglot's list of theirs; Materialize and RisingWave
#: are read as the PostgreSQL they speak. A dialect not named is given a call for every word.
_RESERVED: dict[str, frozenset[str]] = {
    "postgres": _ANSI,
    "materialize": _ANSI,
    "risingwave": _ANSI,
    "redshift": _ANSI - {"CURRENT_CATALOG", "CURRENT_SCHEMA"},
    "ansi": _ANSI,
    "druid": _ANSI,
    "exasol": _ANSI - {"CURRENT_CATALOG"},
    "trino": _ANSI - {"SESSION_USER"},
    "presto": _ANSI - {"SESSION_USER"},
    "athena": _ANSI - {"SESSION_USER"},
    "mysql": _ANSI - {"CURRENT_CATALOG", "CURRENT_SCHEMA", "SESSION_USER"},
    "singlestore": _ANSI - {"CURRENT_CATALOG", "CURRENT_SCHEMA", "SESSION_USER"},
    "sqlite": frozenset({"CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP"}),
    "tsql": frozenset(
        {"CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "CURRENT_USER", "SESSION_USER"}
    ),
}


def _oracle(word: str) -> exp.Expr | None:
    """Oracle's clocks take no empty parentheses: each is called with the precision it has by
    default, and the day is the day of its timestamp."""
    if word == "CURRENT_DATE":
        return exp.Anonymous(this="TRUNC", expressions=[_oracle("CURRENT_TIMESTAMP")])
    if word in ("CURRENT_TIMESTAMP", "LOCALTIMESTAMP"):
        return exp.Anonymous(this=word, expressions=[exp.Literal.number(6)])
    return None


def as_calls(tree: exp.Expr, dialect: str, prune: Callable[[exp.Expr], bool]) -> exp.Expr:
    """``tree`` with each keyword ``dialect`` writes as a bare word it does not reserve written as a
    call, in place, a result column keeping the keyword's name. One the engine has no function for
    is refused by it, as the bare word is where no column has its name. ``prune``: what holds no
    keyword."""
    if dialect == "duckdb":  # its generator writes them
        return tree
    reserved = _RESERVED.get(dialect, frozenset())
    for node in [n for n in tree.walk(prune=prune) if type(n) in _KEYWORDS]:
        word = node.sql(dialect=dialect)
        if not word.isidentifier() or word.upper() in reserved:
            continue
        call = (_oracle(word) if dialect == "oracle" else None) or exp.Anonymous(this=word)
        if _is_a_result(node):
            call = exp.alias_(call, _KEYWORDS[type(node)], quoted=True)
        if node is tree:
            return call
        node.replace(call)
    return tree
