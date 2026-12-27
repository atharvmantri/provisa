# Copyright (c) 2026 Kenneth Stott
# Canary: 6a1f3c92-58d4-4e07-b3a9-2c7e0d41f865
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A MongoDB source as a built-in code source (REQ-2489, REQ-2267), served by Provisa's Rust
worker (rust/connectors/src/mongo.rs), which is given what it serves as data.

WHERE IT IS THE REACH. An engine's own native in-place MongoDB connector wins (REQ-2486 amended
2026-12-26, codehost_connectors.natives_win): DuckDB's mongo extension, Trino's mongodb connector
and ClickHouse's MongoDB table engine keep reading MongoDB sources. The code source is the reach
of an engine with none, the PostgreSQL engine. Its code is written where an engine attaches it,
at the schema build (codesource.attach), never at the source's save: a save on any engine is as it
was, and contacts no MongoDB.

THE SOURCE. Its form is unchanged: a ``host`` and ``port``, or a connection string as its host
(REQ-1985), carrying its own hosts and options (TLS among them), and a ``username`` and password.
A host or user given as a reference to the vault or the environment is declared as a secret and
read at each call, never written resolved; so is the password, which is a reference
(codesource.credentials, refused by name when it is a value). A connection string that names a
user and password of its own holds a credential as a value, refused by name likewise.

THE TABLES. :func:`configuration` writes the code from the source's registered tables (REQ-2489
(4): tables and columns as today): each collection table (one with no pipeline of its own, which
stays Provisa's native read, REQ-1980) is the code's function of its name, reading collection
``table_name`` of database ``schema_name``, each column the value at its document ``path`` (its
name when it names none, #266), typed as it is registered. The code is a function of the source's
row and its tables alone, so a server generating it again writes the same bytes.

THE READS. The worker answers the rows of its function's read, its read context (filters, order,
limit and columns, REQ-2100) compiled by :func:`compiled_read` into a MongoDB find: its filter, in
MongoDB's Extended JSON, holding every filter the context holds, its projection the columns read,
and its sort and limit where they are exact. The engine applies its statement to the rows the
function returns in any case (codehost.residual.read_context), so a filter here may keep more
documents than the statement does, never fewer:

- a text column's comparison keeps each document whose value the worker writes as text the
  engine may keep -- the string, the ObjectId of its hex, the boolean of its word, a number it
  names, a document, an array or a time -- since MongoDB compares a value only with values of its
  own type; a range comparison of text is not sent at all (MongoDB compares strings by their
  bytes, the engine by its collation), nor is any comparison of a json column;
- a value of no form of its column's type is compared by the engine, never sent;
- a timestamp, at MongoDB's millisecond precision, is compared at the millisecond that keeps
  exactly the documents the statement keeps; a date column's day is a range of its UTC day.

A limit, and the order it needs, is sent only where the filter keeps exactly the statement's
documents: every filter on a top-level number, decimal, boolean, date or timestamp field, the
order on such fields with nulls where MongoDB puts them (first ascending).
"""

# Requirements: REQ-2489, REQ-2267, REQ-1985, REQ-2100
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from provisa.codesource.manifest import Manifest
    from provisa.codesource.worker import HostCommand

#: The code's configuration: all a source's code directory holds.
CONFIG_FILE = "mongodb_source.json"
#: The fields the configuration gives; :func:`load_config` refuses one without any by name.
CONFIG_FIELDS = ("address", "port", "username", "password", "tables")
#: The declared secrets a host and a user given as references are read from.
ADDRESS_SECRET = "address"
USERNAME_SECRET = "username"
#: The context keys every read context gives (codehost.residual.read_context).
CONTEXT_KEYS = ("filters", "order_by", "limit", "columns")
_URI_SCHEMES = ("mongodb://", "mongodb+srv://")


class ConfigRefused(ValueError):
    """The MongoDB code source cannot be written as its source and tables give it."""


class ReadRefused(ValueError):
    """A read context the MongoDB find cannot be compiled from: named, never read whole."""


# -- the source -----------------------------------------------------------------------------------


def _refused(code: str, message: str, source_id: str) -> Exception:
    from provisa.codesource.bundle import BundleRefused

    return BundleRefused(code, message, source=source_id)


def _named_user(uri: str) -> bool:
    """Whether connection string ``uri`` names a user of its own (``user[:password]@``)."""
    rest = uri.split("://", 1)[1]
    return "@" in rest.split("/", 1)[0]


def _held(value: str, secret: str, secrets: dict[str, str]) -> str | dict:
    """``value`` as the code holds it: a reference declared as ``secret``, else as given."""
    from provisa.codesource.credentials import SECRET_KEY
    from provisa.codesource.services import is_reference

    if is_reference(value):
        secrets[secret] = value
        return {SECRET_KEY: secret}
    return value


def connection(
    source_id: str, host: str | None, port: int | None, username: str | None, password: str | None
) -> tuple[dict, dict[str, str]]:
    """Where the source is reached and as whom, as the code holds it (references declared, never
    resolved), and the ``secrets`` its mapping declares for them. ``port`` as the row holds it: a
    port of none, and a port 0, is the driver's own, as the native reader takes it
    (fetch.MongoConnection.build). Refused by name: a source naming no host, a credential given
    as a value, and a connection string given a port beside it (REQ-1985)."""
    from provisa.codesource.credentials import held_as_reference
    from provisa.codesource.services import is_reference

    if not host:
        raise _refused(
            "mongodb_host_missing",
            f"source {source_id!r}: a MongoDB source names its host",
            source_id,
        )
    secrets: dict[str, str] = {}
    if not is_reference(host) and "${" in host:
        raise _refused(
            "mongodb_host_reference_embedded",
            f"source {source_id!r}: its host holds a reference to the vault or the environment "
            "inside it; give the whole host or connection string as one reference "
            "(${secret:NAME}, ${env:NAME})",
            source_id,
        )
    if not is_reference(host) and host.startswith(_URI_SCHEMES):
        if port:
            raise _refused(
                "mongodb_connection_string_with_port",
                f"source {source_id!r}: the host is a connection string, which carries its hosts "
                "and ports; leave the port empty",
                source_id,
            )
        if _named_user(host):
            raise _refused(
                "credential_not_reference",
                f"source {source_id!r}: its connection string names a user and password of its "
                "own; give them as the source's username and its password as a reference to the "
                "vault or the environment (${secret:NAME}, ${env:NAME}): a credential is never "
                "written where its code is",
                source_id,
            )
    address = _held(host, ADDRESS_SECRET, secrets)
    user = _held(username, USERNAME_SECRET, secrets) if username else None
    held_password = None
    if user is not None and password:
        # As the driver client is made (fetch.MongoConnection): a password goes with a user.
        auth, declared = held_as_reference(
            {"type": "basic", "password": password}, "password", f"the MongoDB source {source_id}"
        )
        assert auth is not None  # held_as_reference returns the auth it is given
        held_password = auth["password"]
        secrets.update(declared)
    reached = {"address": address, "port": port, "username": user, "password": held_password}
    return reached, secrets


# -- the tables -----------------------------------------------------------------------------------

_INTEGERS = frozenset({"tinyint", "smallint", "integer", "int", "int2", "int4", "int8", "bigint"})
_INTEGERS |= frozenset({"int32", "int64", "long"})
_FLOATS = frozenset({"real", "double", "float", "float4", "float8", "double precision"})
_DECIMALS = frozenset({"decimal", "numeric"})
_TEXTS = frozenset({"varchar", "text", "string", "char", "character", "uuid", "bpchar"})
_TEXTS |= frozenset({"character varying", "objectid"})
_BOOLEANS = frozenset({"boolean", "bool"})
_TIMESTAMPS = frozenset({"timestamp", "timestamptz", "timestamp with time zone"})
_TIMESTAMPS |= frozenset({"timestamp without time zone", "datetime"})
_JSONS = frozenset({"json", "jsonb"})


def decoding(data_type: str) -> str:
    """How the worker reads a value of a column registered as ``data_type``: refused by name for
    a type a document value is read as by no rule here."""
    written = data_type.strip().lower()
    if written.endswith("]") or written.startswith("array"):
        raise ConfigRefused(f"a MongoDB column of type {data_type!r} has no live read")
    base = re.split(r"[(]", written, maxsplit=1)[0].strip()
    for named, kind in (
        (_INTEGERS, "integer"),
        (_FLOATS, "double"),
        (_DECIMALS, "decimal"),
        (_TEXTS, "text"),
        (_BOOLEANS, "boolean"),
        (_TIMESTAMPS, "timestamp"),
        (_JSONS, "json"),
    ):
        if base in named:
            return kind
    if base == "date":
        return "date"
    raise ConfigRefused(f"a MongoDB column of type {data_type!r} has no live read")


#: What a column read as each decoding declares (codesource.manifest).
_DECLARED: dict[str, dict] = {
    "integer": {"kind": "number", "integer": True},
    "double": {"kind": "number"},
    "decimal": {"kind": "decimal"},
    "boolean": {"kind": "boolean"},
    "date": {"kind": "day"},
    "timestamp": {"kind": "date"},
    "json": {"kind": "any"},
    "text": {"kind": "string"},
}


def _is_collection_table(table: dict) -> bool:
    """A table reading its collection: not a pipeline table (REQ-1980), read natively."""
    return not table.get("query_template")


def _column_path(column: dict) -> str:
    """The document path a registered column reads: its ``path``, its name where it names none
    (#266: a column is the field of its name unless registered at a path)."""
    path = column.get("path")
    return path if path else column["column_name"]


def _column_refusal(table: dict) -> str | None:
    """Why a table's columns cannot be read live, by name; None when each can."""
    for column in table["columns"]:
        try:
            decoding(column["type"])
        except ConfigRefused as refused:
            return f"{table['table_name']}.{column['name']}: {refused}"
    return None


def tables_of(source_id: str, tables: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """The collection tables of ``tables`` (registered-table rows, ``state.tables``) of the
    source the code serves, by table name: each its database, collection and columns; and the
    tables it cannot serve, each with why, by name. One such table leaves the others served: a
    table registered in two databases under one name (a function is named by its table alone),
    and a table with a column whose type has no live read."""
    found: dict[str, dict] = {}
    refused: dict[str, str] = {}
    for table in tables:
        if table["source_id"] != source_id or not _is_collection_table(table):
            continue
        name = table["table_name"]
        if name in found or name in refused:
            found.pop(name, None)
            refused[name] = (
                f"{name} is registered in more than one database of the MongoDB source "
                f"{source_id!r}: a table is named once in its source"
            )
            continue
        columns = [
            {"name": c["column_name"], "path": _column_path(c), "type": c["data_type"]}
            for c in table["columns"]
        ]
        why = _column_refusal({"table_name": name, "columns": columns})
        if why is not None:
            refused[name] = why
            continue
        found[name] = {"database": table["schema_name"], "collection": name, "columns": columns}
    return dict(sorted(found.items())), dict(sorted(refused.items()))


def configuration(
    source_id: str, row: dict, tables: list[dict]
) -> tuple[dict, dict[str, str], dict[str, str]]:
    """The code's configuration from the source's ``sources`` row and its registered tables, the
    ``secrets`` its mapping declares, and the tables it does not serve, each with why
    (:func:`tables_of`)."""
    reached, secrets = connection(
        source_id, row["host"], row["port"], row["username"], row["password_ref"]
    )
    served, refused = tables_of(source_id, tables)
    return {**reached, "tables": served}, secrets, refused


def _checked(config: dict) -> dict:
    missing = [f for f in CONFIG_FIELDS if f not in config]
    if missing:
        raise ConfigRefused(f"the MongoDB code source's configuration lacks {', '.join(missing)}")
    return config


def write_code(code_dir: Path, config: dict) -> Path:
    """The code source's code in ``code_dir``: ``config``, which Provisa's Rust worker serves the
    source from (its references named as declared secrets, never values)."""
    _checked(config)
    code_dir.mkdir(parents=True, exist_ok=True)
    (code_dir / CONFIG_FILE).write_text(json.dumps(config, sort_keys=True))
    return code_dir


def load_config(code_dir: Path) -> dict:
    """The configuration :func:`write_code` wrote in ``code_dir``."""
    return _checked(json.loads((code_dir / CONFIG_FILE).read_text()))


# -- the declarations -----------------------------------------------------------------------------


def declarations(config: dict) -> dict:
    """What the code declares: each table a function taking its read context, its rows typed as
    the table's columns are registered, each value nullable."""
    types: dict[str, dict] = {}
    exports: list[dict] = []
    context = {
        "name": "context",
        "optional": False,
        "rest": False,
        "type": {"kind": "ref", "name": "ReadContext"},
    }
    for name, table in config["tables"].items():
        row = f"{name}_row"
        types[row] = {
            "name": row,
            "fields": [
                {
                    "name": c["name"],
                    "optional": False,
                    "default": False,
                    "type": {
                        "kind": "union",
                        "members": [_DECLARED[decoding(c["type"])], {"kind": "null"}],
                    },
                    "description": "",
                }
                for c in table["columns"]
            ],
        }
        exports.append(
            {
                "name": name,
                "tags": ["table"],
                "tag_arguments": [],
                "description": f"{table['database']}.{table['collection']}",
                "signatures": [
                    {
                        "parameters": [context],
                        "returns": {"kind": "array", "element": {"kind": "ref", "name": row}},
                    }
                ],
                "handler": "serve_table",
            }
        )
    return {
        "exports": exports,
        "types": dict(sorted(types.items())),
        "relationships": [],
        "diagnostics": [],
    }


def operations(config: dict) -> dict:
    """What the worker serves the source from: where it is reached and as whom (each reference
    the declared secret it is read from), and how each table's columns are read."""
    from provisa.core.demo_bundles import running_provisa

    return {
        "type": "mongodb",
        "address": config["address"],
        "port": config["port"],
        "username": config["username"],
        "password": config["password"],
        "app_name": f"Provisa/{running_provisa()}",
        "tables": {
            name: {
                "database": table["database"],
                "collection": table["collection"],
                "columns": {
                    c["name"]: {"path": c["path"], "decoding": decoding(c["type"])}
                    for c in table["columns"]
                },
            }
            for name, table in config["tables"].items()
        },
    }


# -- the reads ------------------------------------------------------------------------------------

_RANGES = {"gt": "$gt", "gte": "$gte", "lt": "$lt", "lte": "$lte"}
#: The decodings a filter on which keeps exactly the statement's documents (type-bracketed).
_EXACT_KINDS = frozenset({"integer", "double", "decimal", "boolean", "date", "timestamp"})
_DAY_MS = 86_400_000


def _ms(instant: datetime) -> int:
    """Milliseconds since the epoch of ``instant`` (one with no zone is UTC), cut to the ms."""
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    delta: timedelta = instant - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * 1000 + delta.microseconds // 1000


def _date(ms: int) -> dict:
    return {"$date": {"$numberLong": str(ms)}}


def _midnight(day: date) -> int:
    return _ms(datetime(day.year, day.month, day.day, tzinfo=timezone.utc))


def _no_value(value: Any, kind: str, export: str, column: str) -> ReadRefused:
    return ReadRefused(f"{export}: a filter's value {value!r} is no {kind} for column {column}")


def _number(value: Any, kind: str, export: str, column: str) -> int | float | Decimal:
    if isinstance(value, bool):
        raise _no_value(value, kind, export, column)
    try:
        if kind == "integer":
            if isinstance(value, (float, Decimal)) and value != int(value):
                raise _no_value(value, kind, export, column)
            return int(value)
        if kind == "double":
            return float(value)
        return Decimal(str(value))
    except (TypeError, ValueError, InvalidOperation) as failed:
        raise _no_value(value, kind, export, column) from failed


def _scalar(value: Any, kind: str, export: str, column: str) -> Any:
    """``value`` (a decoded wire value, or the text of a literal) as Python's value of ``kind``;
    refused by name when it is none."""
    if kind in ("integer", "double", "decimal"):
        return _number(value, kind, export, column)
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise _no_value(value, kind, export, column)
    if kind in ("text", "json"):
        if isinstance(value, str):
            return value
        raise _no_value(value, kind, export, column)
    if isinstance(value, datetime):
        return value if kind == "timestamp" else value.date()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day) if kind == "timestamp" else value
    try:
        if kind == "timestamp":
            return datetime.fromisoformat(str(value))
        return date.fromisoformat(str(value))
    except ValueError as failed:
        raise _no_value(value, kind, export, column) from failed


def _has_form(value: Any, kind: str) -> bool:
    """Whether ``value`` has a form of the column type ``kind`` (:func:`_scalar` takes it)."""
    try:
        _scalar(value, kind, "", "")
    except ReadRefused:
        return False
    return True


def _bson(value: Any, kind: str) -> Any:
    """A scalar of ``kind`` in MongoDB's canonical Extended JSON."""
    if kind == "integer":
        return {"$numberLong": str(value)}
    if kind == "double":
        return {"$numberDouble": repr(value)}
    if kind == "decimal":
        return {"$numberDecimal": str(value)}
    return value  # a boolean


def like_regex(pattern: str) -> str:
    """The anchored regular expression matching what SQL's LIKE ``pattern`` (backslash its
    escape) matches, ``%`` any run of characters and ``_`` one, newlines among them."""
    out: list[str] = []
    escaped = False
    for ch in pattern:
        if escaped:
            out.append(re.escape(ch))
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
    if escaped:
        out.append(re.escape("\\"))
    return "\\A" + "".join(out) + "\\z"


@dataclass(frozen=True)
class _Condition:
    """One filter as the find holds it, and whether it keeps exactly the statement's documents."""

    query: dict
    exact: bool


#: The BSON types whose text the worker writes (mongo.rs, ``text``) other than as a string, an
#: ObjectId's hex, a number's or a boolean's text: an equality on text keeps their documents for
#: the engine to compare.
_RENDERED = [
    "object",
    "array",
    "binData",
    "date",
    "regex",
    "dbPointer",
    "javascript",
    "symbol",
    "timestamp",
    "minKey",
    "maxKey",
]
#: Every type but a string's and null's: a pattern keeps their documents for the engine.
_NOT_STRING = [*_RENDERED, "objectId", "bool", "double", "int", "long", "decimal"]
_HEX_ID = re.compile(r"[0-9a-f]{24}")
_INTEGER_TEXT = re.compile(r"-?(0|[1-9][0-9]*)")
#: A decimal of at most 34 digits, a Decimal128's.
_DECIMAL_TEXT = re.compile(r"-?(?=[0-9.]{1,35}$)[0-9]*\.?[0-9]+")


def _exact_texts(text: str) -> list:
    """The values whose text the worker writes as exactly ``text``, of the types whose equality
    MongoDB keeps to their own: the string, the ObjectId of its hex, the boolean of its word."""
    found: list = [text]
    if _HEX_ID.fullmatch(text):
        found.append({"$oid": text})
    if text in ("true", "false"):
        found.append(text == "true")
    return found


def _numbers_of(text: str) -> list:
    """The numbers a value written as ``text`` may be: MongoDB compares numbers of every type
    with each other, so each keeps the documents whose number has another text too."""
    found: list = []
    if _INTEGER_TEXT.fullmatch(text) and -(2**63) <= int(text) < 2**63:
        found.append({"$numberLong": text})
    try:
        number = float(text)
    except ValueError:
        return found
    if number == number and abs(number) != float("inf"):
        found.append({"$numberDouble": repr(number)})
        if _DECIMAL_TEXT.fullmatch(text):
            # A decimal of more digits than a double holds is its own number.
            found.append({"$numberDecimal": text})
    return found


def _text_condition(path: str, op: str, value: Any) -> _Condition | None:
    """A text column's filter, keeping each document whose value the worker writes as text the
    engine may keep: a string, an ObjectId, a boolean or a number the text names, or a value
    written as Extended JSON or as a time. A range is not sent (None): MongoDB compares strings by
    their bytes, the engine by its collation."""
    values = value if op == "in" else [value]
    if any(not isinstance(v, str) for v in values) or op in _RANGES:
        return None
    if op in ("eq", "in"):
        kept = [k for v in values for k in [*_exact_texts(v), *_numbers_of(v)]]
        compared: dict = {path: {"$in": kept}}
        return _Condition({"$or": [compared, {path: {"$type": _RENDERED}}]}, exact=False)
    if op == "ne":
        # A number's text is not the text compared: its document is kept for the engine.
        compared = {path: {"$nin": [*_exact_texts(value), None]}}
        return _Condition({"$or": [compared, {path: {"$type": "array"}}]}, exact=False)
    if op == "like":
        compared = {path: {"$regex": like_regex(value), "$options": "s"}}
        return _Condition({"$or": [compared, {path: {"$type": _NOT_STRING}}]}, exact=False)
    return None


def _timestamp_condition(path: str, op: str, value: Any, export: str, column: str) -> _Condition:
    def at(v: Any) -> tuple[int, bool]:
        instant = _scalar(v, "timestamp", export, column)
        return _ms(instant), instant.microsecond % 1000 != 0

    if op == "in":
        held = [at(v) for v in value]
        # A value finer than a millisecond is no stored value's: it keeps no document.
        return _Condition({path: {"$in": [_date(ms) for ms, finer in held if not finer]}}, True)
    ms, finer = at(value)
    if op == "eq":
        return _Condition({path: {"$in": [] if finer else [_date(ms)]}}, True)
    if op == "ne":
        kept = [None] if finer else [_date(ms), None]
        return _Condition({path: {"$nin": kept}}, True)
    if op in _RANGES:
        # A stored instant is a whole millisecond: past a finer value is past its millisecond.
        if finer:
            sent = {"gt": "$gt", "gte": "$gt", "lt": "$lte", "lte": "$lte"}[op]
        else:
            sent = _RANGES[op]
        return _Condition({path: {sent: _date(ms)}}, True)
    raise ReadRefused(f"{export}: a filter's operator {op!r} has no MongoDB form")


def _day_condition(path: str, op: str, value: Any, export: str, column: str) -> _Condition:
    def day_of(v: Any) -> tuple[dict, dict]:
        start = _midnight(_scalar(v, "date", export, column))
        return _date(start), _date(start + _DAY_MS)

    if op == "in":
        spans = [day_of(v) for v in value]
        return _Condition({"$or": [{path: {"$gte": s, "$lt": e}} for s, e in spans]}, True)
    start, end = day_of(value)
    queries = {
        "eq": {path: {"$gte": start, "$lt": end}},
        "ne": {"$or": [{path: {"$lt": start}}, {path: {"$gte": end}}]},
        "gt": {path: {"$gte": end}},
        "gte": {path: {"$gte": start}},
        "lt": {path: {"$lt": start}},
        "lte": {path: {"$lt": end}},
    }
    if op not in queries:
        raise ReadRefused(f"{export}: a filter's operator {op!r} has no MongoDB form")
    return _Condition(queries[op], True)


def _typed_condition(path: str, kind: str, op: str, value: Any, export: str, column: str) -> dict:
    """A number's or a boolean's filter: compared as MongoDB compares values of its type."""

    def typed(v: Any) -> Any:
        return _bson(_scalar(v, kind, export, column), kind)

    if op == "eq":
        return {path: typed(value)}
    if op == "ne":
        return {path: {"$nin": [typed(value), None]}}
    if op == "in":
        return {path: {"$in": [typed(v) for v in value]}}
    if op in _RANGES:
        return {path: {_RANGES[op]: typed(value)}}
    raise ReadRefused(f"{export}: a filter's operator {op!r} has no MongoDB form")


def _condition(export: str, column: dict, given: dict) -> _Condition | None:
    """One filter of the read context as the find holds it; None for one it does not send."""
    from provisa.codesource.worker import decode

    path, kind, op = column["path"], decoding(column["type"]), given["op"]
    value = decode(given["value"])
    if value is None or (isinstance(value, list) and None in value):
        return None  # a comparison with null keeps no row: the engine's statement says so
    if op not in (*_RANGES, "eq", "ne", "in", "like"):
        raise ReadRefused(f"{export}: a filter's operator {op!r} has no MongoDB form")
    if kind == "json":
        return None  # the worker writes a json value as Extended JSON: the engine compares it
    if kind == "text":
        return _text_condition(path, op, value)
    values = value if op == "in" else [value]
    if op == "like" or not all(_has_form(v, kind) for v in values):
        # A pattern matches text alone, and a value of no form of the column's type (2.5 for an
        # integer column) is compared by the engine: nothing is sent for either.
        return None
    if kind == "timestamp":
        found = _timestamp_condition(path, op, value, export, column["name"])
    elif kind == "date":
        found = _day_condition(path, op, value, export, column["name"])
    else:
        found = _Condition(_typed_condition(path, kind, op, value, export, column["name"]), True)
    # A dotted path reaches into arrays of documents, which the worker reads as no value.
    return _Condition(found.query, found.exact and "." not in path)


def _projection(columns: list[dict]) -> dict[str, int]:
    """The find's projection of ``columns``: each path once, none beneath another read whole,
    ``_id`` left out unless read. A read of no column (a count) reads ``_id`` alone."""
    paths = sorted({c["path"] for c in columns})
    kept = [p for p in paths if not any(p.startswith(q + ".") for q in paths if q != p)]
    if not kept:
        return {"_id": 1}
    projection = dict.fromkeys(kept, 1)
    if not any(p == "_id" or p.startswith("_id.") for p in kept):
        projection["_id"] = 0
    return projection


def _sort(by_name: dict, order_by: list[dict]) -> list[list] | None:
    """The find's sort of ``order_by``; None where MongoDB's order is not the statement's."""
    sort: list[list] = []
    for key in order_by:
        column = by_name[key["column"]]
        descending = bool(key["descending"])
        # MongoDB puts a missing or null value first ascending, last descending.
        if (
            decoding(column["type"]) not in _EXACT_KINDS
            or "." in column["path"]
            or bool(key["nulls_first"]) == descending
        ):
            return None
        sort.append([column["path"], -1 if descending else 1])
    return sort


def compiled_read(config: dict, export: str, context: dict | None) -> dict:
    """REQ-2489 (3): the MongoDB find reading ``export``'s rows as ``context`` (its read context)
    asks: ``filter`` (Extended JSON), ``projection``, and ``sort`` and ``limit`` where exact."""
    if context is None or any(k not in context for k in CONTEXT_KEYS):
        raise ReadRefused(
            f"{export}: a MongoDB table is read with its read context, not {context!r}"
        )
    table = config["tables"][export]
    by_name = {c["name"]: c for c in table["columns"]}
    unknown = [
        n
        for n in [*context["columns"], *(f["column"] for f in context["filters"])]
        + [k["column"] for k in context["order_by"]]
        if n not in by_name
    ]
    if unknown:
        raise ReadRefused(f"{export} has no column {', '.join(sorted(set(unknown)))}")
    conditions = [_condition(export, by_name[f["column"]], f) for f in context["filters"]]
    sent = [c for c in conditions if c is not None]
    exact = len(sent) == len(conditions) and all(c.exact for c in sent)
    sort = _sort(by_name, context["order_by"])
    # The limit, and the order it needs, only where the documents found are the statement's.
    sent_sort: list[list] = []
    sent_limit: int | None = None
    # MongoDB reads a limit of 0 as none: the engine keeps no row of it in any case.
    if exact and sort is not None and context["limit"] is not None and context["limit"] > 0:
        sent_sort, sent_limit = sort, int(context["limit"])
    if not sent:
        query: dict = {}
    elif len(sent) == 1:
        query = sent[0].query
    else:
        query = {"$and": [c.query for c in sent]}
    return {
        "database": table["database"],
        "collection": table["collection"],
        "filter": query,
        "projection": _projection([by_name[n] for n in context["columns"]]),
        "sort": sent_sort,
        "limit": sent_limit,
    }


@dataclass(frozen=True)
class MongoCode:
    """One MongoDB source's code: the configuration :func:`write_code` wrote."""

    config: dict

    @classmethod
    def load(cls, directory: Path) -> MongoCode:
        return cls(load_config(directory))

    def declarations(self) -> dict:
        return declarations(self.config)

    def manifest(self) -> Manifest:
        """Its tables; refused with every problem by name."""
        from provisa.codesource.manifest import PYTHON_RULES, read_manifest

        return read_manifest(self.declarations(), PYTHON_RULES)

    def operations(self) -> dict:
        return operations(self.config)

    def read_context(self, export: str, context: dict | None) -> dict:
        """The read context the worker is given: ``context`` with its compiled find, as JSON."""
        find = compiled_read(self.config, export, context)
        assert context is not None  # compiled_read refuses a read with none
        return {**context, "find": json.dumps(find, sort_keys=True)}

    def host_command(self, directory: Path, manifest: Manifest) -> HostCommand:
        """How Provisa's Rust worker serves the code ``directory`` holds, each read's find
        compiled here."""
        import dataclasses

        from provisa.codesource.connectors import connector_command

        command = connector_command(directory, self.operations(), manifest)
        return dataclasses.replace(command, reads=self.read_context)


def serves_as_table(state: Any, source_id: str, table_name: str) -> bool:
    """The MongoDB type's ``serves_as_table`` hook (codesource.attach.code_serves_as_table): a
    collection table the code serves (:func:`tables_of`) is attached as a table; a pipeline table
    (REQ-1980) stays the native read it is."""
    return table_name in tables_of(source_id, state.tables)[0]
