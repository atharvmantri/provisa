# Copyright (c) 2026 Kenneth Stott
# Canary: 2d628583-9e9d-4e9c-9067-b5897cce0d64
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a Looker instance's LookML says of the data under it (REQ-2495): each view that is a
table of a database, its columns and measures, and the joins its explores make, read from the API
(``/lookml_models``, ``/lookml_models/{model}/explores/{explore}``, ``/connections/{name}``).

Nothing is guessed. A dimension is a column only where its SQL is ``${TABLE}.<column>``; a view is
a table only where its ``sql_table_name`` names one; a join relates two columns only where its
``sql_on`` (or ``foreign_key``) equates two such dimensions; a measure has an expression only where
its LookML translates to SQL exactly. Everything else is kept with the reason it was not read, never
proposed from an approximation.
"""

# Requirements: REQ-2495

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from provisa.looker.api import LookerApi

#: How many rows of one table meet one row of the other.
Cardinality = Literal["many-to-one", "one-to-many", "one-to-one", "many-to-many"]

#: Looker's join relationship -> the cardinality from the explore's side to the joined view.
CARDINALITY: dict[str, Cardinality] = {
    "many_to_one": "many-to-one",
    "one_to_many": "one-to-many",
    "one_to_one": "one-to-one",
    "many_to_many": "many-to-many",
}

#: A measure type -> the SQL aggregate it is, over its ``sql``.
AGGREGATES = {
    "sum": "SUM({})",
    "average": "AVG({})",
    "min": "MIN({})",
    "max": "MAX({})",
    "count_distinct": "COUNT(DISTINCT {})",
}

_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)'
_TABLE_COLUMN = re.compile(rf"^\s*\$\{{TABLE\}}\.({_IDENT})\s*$")
_TABLE_REF = re.compile(rf"\$\{{TABLE\}}\.({_IDENT})")
_RELATION = re.compile(rf"^\s*{_IDENT}(?:\.{_IDENT}){{0,2}}\s*$")
_REF = re.compile(r"\$\{([^}]*)\}")
_EQUALITY = re.compile(r"^\s*\$\{([\w.]+)\}\s*=\s*\$\{([\w.]+)\}\s*$")
_AND = re.compile(r"\s+AND\s+", re.IGNORECASE)


class LookmlHidden(RuntimeError):
    """The API user may not see an explore's LookML, so its fields carry no SQL: the source's key
    pair needs a role with the see_lookml permission on the model."""

    def __init__(self, model: str, explore: str):
        super().__init__(
            f"explore {model}.{explore}: the API user may not see its LookML (see_lookml), so "
            "its fields' SQL is not returned"
        )


class Untranslated(ValueError):
    """Why a piece of LookML is not read as SQL."""


def _unquoted(identifier: str) -> str:
    identifier = identifier.strip()
    if identifier[:1] in '"`[' and len(identifier) > 1:
        return identifier[1:-1]
    return identifier


def column_of(sql: str | None) -> str | None:
    """The column a dimension's SQL is, where it is ``${TABLE}.<column>``; None otherwise."""
    if sql is None:
        return None
    found = _TABLE_COLUMN.match(sql)
    return _unquoted(found.group(1)) if found else None


@dataclass(frozen=True)
class Backing:
    """The table of a database a view reads: the Looker connection's dialect and host, and the
    relation its ``sql_table_name`` names (a part it leaves out is the connection's)."""

    kind: str
    server: str | None
    database: str | None
    schema: str | None
    table: str


@dataclass(frozen=True)
class Column:
    name: str  # the database column
    data_type: str  # Looker's type of the dimension
    description: str | None
    field: str  # the LookML field (view.field) that reads it
    label: str | None
    primary_key: bool


@dataclass(frozen=True)
class Measure:
    name: str  # the LookML field, view.measure
    view: str
    description: str | None
    label: str | None
    lookml: str | None  # the measure's own sql, as LookML writes it
    definition: str  # the measure as LookML states it: its type, sql and filters, as JSON
    expression: str | None  # the SQL over the view's table; None where not translated
    unresolved: str | None  # why it was not translated


@dataclass(frozen=True)
class View:
    name: str
    model: str
    connection: str
    sql_table_name: str | None
    backing: Backing | None
    unresolved: str | None  # why it names no table
    columns: tuple[Column, ...]
    measures: tuple[Measure, ...]
    #: Every dimension's physical column, by field name (``order_id``), None where its SQL is
    #: not a column; a join's ``${view.field}`` resolves through it.
    dimension_columns: dict[str, str | None]
    primary_key: str | None  # the primary key dimension's field name


@dataclass(frozen=True)
class Join:
    explore: str  # model.explore
    from_view: str | None
    from_field: str | None  # the dimension of from_view (its name in the view) it equates
    from_column: str | None  # that dimension's column
    to_view: str
    to_field: str | None
    to_column: str | None
    cardinality: Cardinality
    sql_on: str | None
    unresolved: str | None  # why it relates no two columns


@dataclass
class Metadata:
    views: dict[str, View]
    joins: list[Join]


def backing_of(sql_table_name: str | None, connection: dict) -> Backing:
    """The table ``sql_table_name`` names on ``connection`` (Looker's DBConnection). Raises
    :class:`Untranslated` where it names none."""
    if sql_table_name is None:
        raise Untranslated("no sql_table_name: a derived table, or LookML hidden from the API user")
    if not _RELATION.match(sql_table_name):
        raise Untranslated(f"derived table: {sql_table_name.strip()[:200]} is not a table name")
    parts = [_unquoted(p) for p in re.findall(_IDENT, sql_table_name)]
    database, schema = connection["database"], connection["schema"]
    if len(parts) == 3:
        database, schema = parts[0], parts[1]
    elif len(parts) == 2:
        schema = parts[0]
    return Backing(
        kind=connection["dialect_name"],
        server=connection["host"],
        database=database,
        schema=schema,
        table=parts[-1],
    )


def translated(measure: dict, own: str, columns: dict[str, str | None]) -> str:
    """A measure's SQL over its view's table. ``own``: its view; ``columns``: the view's
    dimensions' columns. Raises :class:`Untranslated` naming why it has none."""
    kind = measure["type"]
    if measure.get("filters"):
        raise Untranslated("filtered measure: its Looker filter expressions are not translated")
    if kind == "count":
        return "COUNT(*)"
    if kind not in AGGREGATES:
        raise Untranslated(f"measure type {kind!r} is not translated")
    sql = measure["sql"]
    if not sql:
        raise Untranslated("the measure carries no SQL (LookML hidden from the API user)")
    if "{%" in sql or "{{" in sql:
        raise Untranslated("the measure's SQL is templated (Liquid)")

    def column(ref: re.Match[str]) -> str:
        name = ref.group(1)
        view, _, dim = name.rpartition(".")
        if name.startswith("TABLE") or (view and view != own):
            raise Untranslated(f"${{{name}}} is not a column of view {own}")
        found = columns.get(dim)
        if found is None:
            raise Untranslated(f"${{{name}}} is not a column of view {own}")
        return found

    body = _REF.sub(column, _TABLE_REF.sub(lambda m: _unquoted(m.group(1)), sql))
    return AGGREGATES[kind].format(body.strip())


def _measure(f: dict, view: str, columns: dict[str, str | None]) -> Measure:
    expression: str | None = None
    why: str | None = None
    try:
        expression = translated(f, view, columns)
    except Untranslated as refused:
        why = str(refused)
    return Measure(
        name=f"{view}.{f['name'].rpartition('.')[2]}",
        view=view,
        description=f["description"],
        label=f["label_short"],
        lookml=f["sql"],
        definition=json.dumps(
            {"type": f["type"], "sql": f["sql"], "filters": f.get("filters")}, sort_keys=True
        ),
        expression=expression,
        unresolved=why,
    )


def _view(
    explore: dict,
    name: str,
    sql_table_name: str | None,
    dims: list[dict],
    meas: list[dict],
    connection: dict,
) -> View:
    dimension_columns: dict[str, str | None] = {}
    columns: list[Column] = []
    primary = None
    for f in dims:
        short = f["name"].rpartition(".")[2]
        col = column_of(f["sql"])
        dimension_columns[short] = col
        if f["primary_key"]:
            primary = short
        # A dimension group's timeframes each read the one column; it is the column's once.
        if col is not None and f["dimension_group"] is None:
            columns.append(
                Column(
                    name=col,
                    data_type=f["type"],
                    description=f["description"],
                    field=f"{name}.{short}",
                    label=f["label_short"],
                    primary_key=bool(f["primary_key"]),
                )
            )
    backing: Backing | None = None
    why: str | None = None
    try:
        backing = backing_of(sql_table_name, connection)
    except Untranslated as refused:
        why = str(refused)
    return View(
        name=name,
        model=explore["model_name"],
        connection=explore["connection_name"],
        sql_table_name=sql_table_name,
        backing=backing,
        unresolved=why,
        columns=tuple(columns),
        measures=tuple(_measure(f, name, dimension_columns) for f in meas),
        dimension_columns=dimension_columns,
        primary_key=primary,
    )


def _views(explore: dict, connection: dict) -> tuple[dict[str, str], dict[str, View]]:
    """The explore's views by name, and each alias it joins a view as -> the view's name."""
    alias_view = {explore["name"]: explore["view_name"]}
    tables = {explore["view_name"]: explore["sql_table_name"]}
    for join in explore["joins"]:
        view = join["from"] if join["from"] else join["name"]
        alias_view[join["name"]] = view
        tables[view] = join["sql_table_name"]
    dims: dict[str, list[dict]] = {view: [] for view in tables}
    meas: dict[str, list[dict]] = {view: [] for view in tables}
    for kind, into in (("dimensions", dims), ("measures", meas)):
        for f in explore["fields"][kind]:
            view = alias_view[f["view"]]
            # A view joined under two aliases lists its fields under each: it is read once.
            short = f["name"].rpartition(".")[2]
            if all(g["name"].rpartition(".")[2] != short for g in into[view]):
                into[view].append(f)
    views = {
        name: _view(explore, name, sql_table_name, dims[name], meas[name], connection)
        for name, sql_table_name in tables.items()
    }
    return alias_view, views


def _resolve(ref: str, alias_view: dict[str, str], views: dict[str, View]) -> tuple[str, str, str]:
    alias, _, dim = ref.rpartition(".")
    if alias not in alias_view:
        raise Untranslated(f"${{{ref}}} names no view of the explore")
    view = alias_view[alias]
    column = views[view].dimension_columns.get(dim)
    if column is None:
        raise Untranslated(f"${{{ref}}} is not a column")
    return view, dim, column


def _pair(
    explore: dict, join: dict, alias_view: dict[str, str], views: dict[str, View]
) -> tuple[str, str, str, str, str]:
    """The explore's side of a join and the joined view's: (from view, from field, from column,
    to field, to column). Raises :class:`Untranslated` naming why there is none."""
    to_view = alias_view[join["name"]]
    if join["foreign_key"]:
        # foreign_key: a dimension of the explore's base view equal to the joined view's key.
        base = alias_view[explore["name"]]
        from_col = views[base].dimension_columns.get(join["foreign_key"])
        key = views[to_view].primary_key
        to_col = None if key is None else views[to_view].dimension_columns[key]
        if from_col is None or key is None or to_col is None:
            raise Untranslated("foreign_key names no column pair")
        return base, join["foreign_key"], from_col, key, to_col
    sql_on = join["sql_on"]
    if not sql_on:
        raise Untranslated("the join states no sql_on (LookML hidden, or a cross join)")
    pairs: list[re.Match[str]] = []
    for part in _AND.split(sql_on.strip()):
        pair = _EQUALITY.match(part)
        if pair is None:
            raise Untranslated("sql_on is not an equality of two fields")
        pairs.append(pair)
    if len(pairs) > 1:
        raise Untranslated("a join on more than one column pair is not read")
    pair = pairs[0]
    a = _resolve(pair.group(1), alias_view, views)
    b = _resolve(pair.group(2), alias_view, views)
    if a[0] == to_view and b[0] != to_view:
        a, b = b, a
    if b[0] != to_view or a[0] == to_view:
        raise Untranslated("sql_on does not equate the joined view with another")
    return a[0], a[1], a[2], b[1], b[2]


def _joins(explore: dict, alias_view: dict[str, str], views: dict[str, View]) -> list[Join]:
    where = f"{explore['model_name']}.{explore['name']}"
    found = []
    for join in explore["joins"]:
        to_view = alias_view[join["name"]]
        cardinality = CARDINALITY[join["relationship"]]
        try:
            from_view, from_field, from_col, to_field, to_col = _pair(
                explore, join, alias_view, views
            )
        except Untranslated as refused:
            found.append(
                Join(
                    where,
                    None,
                    None,
                    None,
                    to_view,
                    None,
                    None,
                    cardinality,
                    join["sql_on"],
                    str(refused),
                )
            )
            continue
        found.append(
            Join(
                where,
                from_view,
                from_field,
                from_col,
                to_view,
                to_field,
                to_col,
                cardinality,
                join["sql_on"],
                None,
            )
        )
    return found


def read_explores(explores: list[dict], connections: dict[str, dict]) -> Metadata:
    """The views and joins of ``explores`` (each Looker's LookmlModelExplore), over their
    ``connections`` by name. A view in several explores is read once, from the first."""
    meta = Metadata(views={}, joins=[])
    for explore in explores:
        if explore["can_see_lookml"] is False:
            raise LookmlHidden(explore["model_name"], explore["name"])
        alias_view, views = _views(explore, connections[explore["connection_name"]])
        for name, view in views.items():
            meta.views.setdefault(name, view)
        meta.joins.extend(_joins(explore, alias_view, views))
    return meta


async def fetch(api: LookerApi) -> Metadata:
    """Every explore of every LookML model, with the connections they read."""
    explores = []
    for model in await api.paged("/lookml_models"):
        for nav in model["explores"]:
            explores.append(await api.get(f"/lookml_models/{model['name']}/explores/{nav['name']}"))
    connections = {
        name: await api.get(f"/connections/{name}")
        for name in sorted({e["connection_name"] for e in explores})
    }
    return read_explores(explores, connections)


async def content(api: LookerApi) -> dict[str, list[dict]]:
    """The looks and dashboards, each paged."""
    return {
        "looks": await api.paged("/looks/search"),
        "dashboards": await api.paged("/dashboards/search"),
    }
