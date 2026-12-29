# Copyright (c) 2026 Kenneth Stott
# Canary: e9dc23b5-8d04-4204-89f5-05ac9d15547c
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a materialized view's columns start with: the masks of the source columns each comes from,
and those columns' role restrictions, stored as the view's own (REQ-1922).

One walk of the view's definition (:class:`_Origins`, over ``transform_view_rules.output_lineage``)
tells what is copied, through plain views, views judged by their sources, ontology Classes, common
table expressions and derived tables: for each column the source columns its value is computed
from, those tested on the way to it (an EXISTS, a join's condition, a WHERE, a HAVING, a GROUP BY,
a DISTINCT ON, an ORDER BY that cuts), which mask and hide it as wholly as one it computes with
does -- and one that decides which rows the view has, masked for a role, hides the view from it --
and the expression that computes it; for the view, the tables it reads and their domains.

Run in the transaction that registers the view, after its rows are written. Each column holds the
record of it (``table_columns.rules_from``): the source columns its rules were copied from, the
expression, the masks they gave it, the tables the view read, the roles its author acted as, and
what the configuration file that declares it, if one does, states. From then on the rules are the
owner's to change, and nothing done at a source follows. A column with no record, or one whose
source columns or expression are others now, is due its rules, and what its owner had opened is
closed. Until every column of a view has them the view is not judged by its own rules but by its
sources' (:func:`judged_by_their_own`), as a plain one is. So is a view made before there was a
record, until it is made again; one that waits (``awaits``): for a table its definition names that
is not registered yet, for its author's right to a domain that a table registered or bound to a
Class since brought to it (REQ-1531), or for a definition that can be followed, which one calling
a command that is no code command, or reading what no registered table is known to give, is not."""

# Requirements: REQ-1531, REQ-1922, REQ-2059, REQ-2163, REQ-2278, REQ-2281

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import select
from sqlglot import exp

from provisa.core.models import DERIVED_SOURCE_ID
from provisa.core.schema_org import (
    domains,
    registered_tables,
    table_columns,
    tracked_functions,
)

if TYPE_CHECKING:
    from provisa.core.database import Connection
    from provisa.core.models import Table
    from provisa.entities.served import ServedTable

#: A registered column: its table's id and its name.
_Column = tuple[int, str]


@dataclass(frozen=True)
class _Origin:
    """Where a column comes from: the source columns its value is ``given`` by, and those only
    ``tested`` on the way to it; whether it holds one's values as they are (``carried``); how it is
    ``written``, down to the stored columns; and whether everything it may be of is known
    (``placed``). ``filtering``: those of the ones tested that decide which rows its view has."""

    given: frozenset[_Column] = frozenset()
    tested: frozenset[_Column] = frozenset()
    carried: bool = True
    written: frozenset[str] = frozenset()
    placed: bool = True
    filtering: frozenset[_Column] = frozenset()

    def fed(self, by: "_Origin") -> "_Origin":
        """This one, a source column of it being filled from ``by``."""
        return _Origin(
            self.given | by.given,
            self.tested | by.tested,
            self.carried and by.carried,
            self.written | by.written,
            self.placed and by.placed,
            self.filtering | by.filtering,
        )


class Held(NamedTuple):
    """A view's column as stored: its mask list, its readers, and the record of what its rules
    were copied from; None where they never were."""

    masks: list[dict]
    readers: list[str]
    record: dict[str, Any] | None
    data_type: str | None


@dataclass
class Stored:
    """The views in service, as stored."""

    #: Each one's columns, by its table's id.
    columns: dict[int, dict[str, Held]] = field(default_factory=dict)
    #: Those declared materialized, but one landed for a transform or a command it applies.
    ruled_alone: set[int] = field(default_factory=set)


#: The columns of a hub, values, link or edge table that hold what a source column holds; the
#: others are the build's own (a hub key, a score, a date, a rule's name).
_HOLDING = {
    "hub": frozenset({"display_name", "norm_name"}),
    "values": frozenset({"value"}),
    "links": frozenset({"raw_value", "norm_value", "row_key"}),
    "edges": frozenset({"source_row", "span", "spelling"}),
}
_NAME_ROLES = ("name", "alias")


def stored_alone(
    row: Mapping[str, Any], transforms: Iterable[str], commands: Iterable[str]
) -> bool:
    """Whether the registered view ``row`` is landed, declared materialized or not, and read from
    its stored table alone."""
    from provisa.entities.served import stored_view_of
    from provisa.mv.view_read import lands_stored_read
    from provisa.reference_library.domain_tables import owned_kind

    return (
        lands_stored_read(defined_sql(row), set(transforms), set(commands))
        # REQ-2282: a domain's library documents and sections are read from their stored
        # tables alone, as tables the domain owns (mv.view_read: owned views).
        or owned_kind(dict(row)) is not None
        # REQ-2281: an entity view's rows are its build's, in its stored table alone.
        or stored_view_of(row) is not None
    )


def defined_sql(row: Mapping[str, Any]) -> str:
    """The registered view ``row``'s SQL as defined, in the model's terms."""
    return row["view_sql"].rstrip().rstrip(";")


async def stored_rules(conn: "Connection") -> Stored:
    """The views in service as stored now: what :func:`copy_source_rules` tells what a registration
    changed from."""
    out = Stored()
    views = await conn.execute_core(
        select(registered_tables).where(
            registered_tables.c.source_id == DERIVED_SOURCE_ID,
            registered_tables.c.view_sql.is_not(None),
            registered_tables.c.materialize.is_(True),
            registered_tables.c.retired.is_(False),
        )
    )
    if held := [dict(r._mapping) for r in views.fetchall()]:
        applied = await _applied(conn)
        out.ruled_alone = {row["id"] for row in held if not stored_alone(row, *applied)}
    rows = await conn.execute_core(
        select(
            table_columns.c.table_id,
            table_columns.c.column_name,
            table_columns.c.masks,
            table_columns.c.visible_to,
            table_columns.c.rules_from,
            table_columns.c.data_type,
        )
        .join(registered_tables, registered_tables.c.id == table_columns.c.table_id)
        .where(
            registered_tables.c.source_id == DERIVED_SOURCE_ID,
            registered_tables.c.view_sql.is_not(None),
            registered_tables.c.retired.is_(False),
            table_columns.c.retired.is_(False),
        )
    )
    for r in rows.fetchall():
        held = Held(r.masks, r.visible_to, r.rules_from, r.data_type)
        out.columns.setdefault(r.table_id, {})[r.column_name] = held
    return out


def _copied(record: dict[str, Any] | None) -> bool:
    """Whether ``record`` is of rules copied, not of what is waited for."""
    return record is not None and not record["awaits"]


async def judged_by_their_own(conn: "Connection") -> set[int]:
    """The materialized views judged by their own rules alone: those whose every column has had its
    rules copied, from the source columns it is read from now, by the expression that computes it
    now, the view reading no table it did not then."""
    from provisa.entities.reading import one_reading

    stored = await stored_rules(conn)
    recorded = {
        table_id
        for table_id, columns in stored.columns.items()
        if all(_copied(held.record) for held in columns.values())
    }
    if not recorded:
        return set()
    model = await _Model.read(conn)
    read = _Origins(model, model.definitions)
    out: set[int] = set()
    with one_reading(conn):
        for table_id in recorded & model.ruled_alone:
            columns = stored.columns[table_id]
            if model.called(table_id):
                continue
            # A source removed since took none of the rules copied from it.
            if not model.awaited(table_id):
                if model.read_since(table_id, columns):
                    continue
                origins = await read.of(table_id)
                if any(
                    not origins[name].placed or not model.of_record(held.record, origins[name])
                    for name, held in columns.items()
                ):
                    continue
            out.add(table_id)
    return out


async def copy_source_rules(
    conn: "Connection",
    before: Stored,
    *,
    only: int | None = None,
    declared: Iterable["Table"] | None = None,
    author: Collection[str] | None,
) -> None:
    """Give each column due them its sources' masks and role restrictions: those of the views
    registered, and those of any other view whose rules were copied before and that a table or a
    plain view registered now gives another source. ``before``: :func:`stored_rules` as the
    registration began. ``only``: the one table registered. ``declared``: those of a configuration
    loaded, which writes a view's columns as its file states them: one whose masks (or readers) it
    changed starts again from the sources', beside what the file states. ``author``: the roles
    whoever saves that one table acts as, whose domains a table its definition comes to read later
    is to be in (REQ-1531); None for a file, and for one no domain limits."""
    from provisa.entities.reading import one_reading

    now = await stored_rules(conn)
    if declared is None and only not in now.columns:
        if all(h.record is None for held in now.columns.values() for h in held.values()):
            return  # no view is a table registered, and none waits for one
    model = await _Model.read(conn)
    saved: set[int | None]
    if declared is None:
        saved = {only}
    else:
        stated = {(t.source_id, t.schema_name, t.table_name) for t in declared}
        saved = {t for t, row in model.rows.items() if _address(row) in stated}
    read = _Origins(model, model.definitions)
    with one_reading(conn):  # every column of an entity's asks what feeds it
        due = await _due(
            model,
            read,
            now,
            before,
            saved,
            whole=declared is not None,
            author=None if author is None else sorted(author),
        )
        copier = await _Copier.of(
            model, due, now, before, stating=saved if declared is not None else ()
        )
        for table_id in due.columns:
            await copier.settle(table_id)


async def settle(conn: "Connection") -> None:
    """Give the materialized views that wait their rules, where what they wait for has come: a
    table bound to an ontology Class, a role given a domain. A model build asks it before it reads
    the views (``app_rebuild.store_what_the_build_generates``), whatever change it follows."""
    await copy_source_rules(conn, await stored_rules(conn), author=None)


@dataclass
class _Due:
    """What a registration has to copy."""

    #: Each view's columns due, with whether its masks are and its readers.
    columns: dict[int, dict[str, tuple[bool, bool]]] = field(default_factory=dict)
    #: The views judged by their own rules once they are copied.
    own: set[int] = field(default_factory=set)
    #: The record each column copied is given.
    records: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)
    #: The columns whose rules stay, to be fitted to the type they were given since.
    retyped: set[_Column] = field(default_factory=set)


async def _due(
    model: "_Model",
    read: "_Origins",
    now: Stored,
    before: Stored,
    saved: set[int | None],
    *,
    whole: bool,
    author: list[str] | None,
) -> _Due:
    """The columns due their rules, a view's after those of the views it reads. ``whole``: a
    configuration is loaded."""
    from provisa.core.repositories import table as table_repo

    async def wait(table_id: int, reasons: Iterable[str], by: list[str] | None) -> None:
        record = {"awaits": sorted(reasons), "author": by}
        held = now.columns[table_id]
        if any(h.record != record for h in held.values()):
            await table_repo.update_column_values(
                model.conn, table_id, list(held), {"rules_from": record}
            )

    due = _Due()
    for table_id in sorted(now.columns, key=model.depth):
        columns = now.columns[table_id]
        was = before.columns.get(table_id, {})
        if table_id in model.owned:
            if whole or table_id in saved:  # the system's own table: its new columns alone
                found = {n: _changed(h, was.get(n), whole) for n, h in columns.items()}
                due.columns[table_id] = {n: d for n, d in found.items() if any(d)}
                due.own.add(table_id)
            continue
        recorded = any(held.record is not None for held in columns.values())
        if table_id not in model.ruled_alone:
            if table_id in saved and recorded:  # it starts anew, should it be ruled alone again
                await table_repo.update_column_values(
                    model.conn, table_id, list(columns), {"rules_from": None}
                )
            continue
        if not recorded and (
            table_id not in saved or (table_id in before.ruled_alone and not whole)
        ):
            continue  # made before there was a record: judged by its sources until it is made again
        copied = all(_copied(held.record) for held in columns.values())
        # Whoever saved it last, or, of a column no save since has given a record, before.
        authors = [author] if table_id in saved else model.authors(columns)
        called = model.called(table_id)
        if awaited := model.awaited(table_id) | called:
            waits = table_id in saved or bool(saved & model.behind(table_id) & now.columns.keys())
            if waits:
                await wait(table_id, awaited, authors[0])
            elif copied and not called:
                due.own.add(table_id)
            continue
        origins = await read.of(table_id)
        since = model.read_since(table_id, columns)
        reasons = [f"what {n} is computed from" for n, o in origins.items() if not o.placed]
        if table_id not in saved and (since or not copied):
            # Its author's save asked it of the tables there were (domain_guard).
            found = model.domains_behind(model.definitions[table_id], due.own)
            reasons += [f"domain {d}" for d in sorted(model.out_of_reach(authors, found))]
        if reasons:
            if not copied or table_id in saved:
                await wait(table_id, reasons, authors[0])
            continue  # one copied before stays as it was, and judged by its sources
        due.own.add(table_id)
        reads = model.addresses(model.behind(table_id))
        for name, held in columns.items():
            record = held.record if name in was or table_id not in saved else None
            filed = {"masks": _bare(held.masks), "readers": held.readers}
            stated = filed if whole and table_id in saved else (held.record or {}).get("stated")
            retyped = name in was and was[name].data_type != held.data_type
            of_record = model.of_record(record, origins[name], exact=table_id in saved)
            if not of_record or (since and table_id not in saved):
                needed = (True, True)
            elif table_id not in saved:
                continue
            elif not whole:
                needed = (False, False)
            elif record is not None and record.get("stated") == filed:
                # The file states of it what it did before: what its owner made of it since stays.
                needed = (False, False)
                kept = {"masks": was[name].masks, "visible_to": was[name].readers}
                if any(model.columns[table_id][name][k] != v for k, v in kept.items()):
                    model.columns[table_id][name].update(kept)
                    await table_repo.update_column_values(model.conn, table_id, name, kept)
            else:
                needed = _changed(held, was.get(name), whole)
            if retyped and not needed[0]:
                due.retyped.add((table_id, name))
            due.columns.setdefault(table_id, {})[name] = needed
            due.records.setdefault(table_id, {})[name] = {
                **model.record_of(origins[name]),
                "reads": reads,
                "author": authors[0],
                "stated": stated,
            }
    return due


def _changed(held: Held, was: Held | None, whole: bool) -> tuple[bool, bool]:
    """Whether a registration gave a column masks, and readers, other than it held."""
    if was is None:
        return True, True
    if not whole:
        return False, False
    return _bare(held.masks) != _bare(was.masks), held.readers != was.readers


def _address(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return row["source_id"], row["schema_name"], row["table_name"]


def _bare(masks: Iterable[dict]) -> list[dict]:
    """A mask list as its readers read it, one text for one list: without why each entry is what it
    is, or the fields its mask does not use. A constant's value is one it does: None is NULL."""

    def used(mask: dict) -> dict:
        constant = mask["type"] == "constant"
        return {k: v for k, v in mask.items() if v is not None or (constant and k == "value")}

    return [
        {"to": e.get("to"), "mask": None if e.get("mask") is None else used(e["mask"])}
        for e in masks
    ]


async def _applied(conn: "Connection") -> tuple[dict[str, dict], dict[str, dict]]:
    """The org's column transforms by name, and its code commands by the name a statement calls
    each by."""
    from provisa.codesource.columns import COLUMN_TRANSFORM
    from provisa.codesource.commands import CODE_COMMAND
    from provisa.core.command_bindings import binding_name

    transforms: dict[str, dict] = {}
    commands: dict[str, dict] = {}
    found = await conn.execute_core(
        select(tracked_functions).where(
            tracked_functions.c.impl_kind.in_([COLUMN_TRANSFORM, CODE_COMMAND])
        )
    )
    for r in found.fetchall():
        row = dict(r._mapping)
        if row["impl_kind"] == COLUMN_TRANSFORM:
            transforms[row["name"]] = row
        elif (name := binding_name(row, "sql")) is not None:
            commands[name] = row
    return transforms, commands


def _names(rows: Iterable[dict]) -> tuple[dict[str, int], dict[str, set[int]]]:
    """Each name a definition may call a registered table by, to the table; and to every table it
    may be, where more than one is. A domain's name for a table comes before a schema's
    (REQ-1366)."""
    from provisa.compiler.naming import apply_sql_name, domain_to_sql_name
    from provisa.compiler.table_spellings import row_spellings

    every: dict[str, set[int]] = {}
    of_domain: dict[str, set[int]] = {}
    for row in rows:
        domain = domain_to_sql_name(row["domain_id"])
        spelled = row_spellings(row, None)
        if row["alias"]:
            spelled.append((domain, apply_sql_name(row["alias"])))
        for parts in spelled:
            every.setdefault(".".join(parts), set()).add(row["id"])
            if len(parts) == 2 and parts[0] == domain:
                of_domain.setdefault(".".join(parts), set()).add(row["id"])
    chosen = {name: of_domain.get(name, ids) for name, ids in every.items()}
    folded: dict[str, set[int]] = {}  # by any letter case, which engines differ on
    for name, ids in every.items():
        folded.setdefault(name.lower(), set()).update(ids)
    return {name: next(iter(ids)) for name, ids in chosen.items() if len(ids) == 1}, folded


async def domains_behind(conn: "Connection", view_sql: str) -> set[str]:
    """The domains of every table a view defined by ``view_sql`` and declared materialized would
    hold data of: those it names, and those read by the views and ontology Classes among them, but
    for a view judged by its own rules, which opens what it holds. None for one landed for a
    transform or a command it applies, which stays judged by its sources."""
    from provisa.mv.view_read import lands_stored_read

    model = await _Model.read(conn, also=view_sql)
    if lands_stored_read(view_sql, set(model.transforms), set(model.commands)):
        return set()
    return model.domains_behind(view_sql, await judged_by_their_own(conn))


async def domains_named(conn: "Connection", names: Collection[str]) -> set[str]:
    """The domains of the tables a definition calls by ``names`` (each qualified as it is there):
    those of every table a name may mean, and, where it is an ontology Class's (REQ-2163), of
    every table that is bound to it. A name no registered table has gives none."""
    found = await conn.execute_core(
        select(registered_tables).where(registered_tables.c.retired.is_(False))
    )
    rows = {r.id: dict(r._mapping) for r in found.fetchall()}
    table_map, may_name = _names(rows.values())
    classes = await _classes(conn, names)
    out: set[str] = set()
    for name in names:
        if (row := classes.get(name.lower())) is not None:
            out |= {rows[b["table_id"]]["domain_id"] for b in row["class_bindings"]}
        elif (table_id := table_map.get(name)) is not None:
            out.add(rows[table_id]["domain_id"])
        else:
            out |= {rows[t]["domain_id"] for t in may_name.get(name.lower(), ())}
    return out


@dataclass
class _Model:
    """The model as registered."""

    conn: "Connection"
    rows: dict[int, dict]
    columns: dict[int, dict[str, dict]]
    table_map: dict[str, int]
    may_name: dict[str, set[int]]
    transforms: dict[str, dict]
    commands: dict[str, dict]
    #: The column pairs the registered relationships relate rows by, both ways.
    related: set[tuple[_Column, _Column]]
    #: The roles as the model's build expands them, and each one's chain.
    roles: dict[str, dict]
    chains: dict[str, list[str]]
    #: The body of each ontology Class (REQ-2163), by the name it is read by.
    classes: dict[str, str]
    #: The definition of every view but those the system owns, by its id.
    definitions: dict[int, str] = field(default_factory=dict)
    #: The materialized views the system owns: an entity's (REQ-2281), a library's (REQ-2282).
    owned: set[int] = field(default_factory=set)
    #: The views judged by their own rules once those are copied: each declared materialized, but
    #: one landed for a transform or a command it applies.
    ruled_alone: set[int] = field(default_factory=set)

    @classmethod
    async def read(cls, conn: "Connection", *, also: str = "") -> "_Model":
        """``also``: a definition not registered, that names an ontology Class maybe."""
        from provisa.entities.served import is_entity_view
        from provisa.reference_library.domain_tables import owned_kind

        found = await conn.execute_core(
            select(registered_tables).where(registered_tables.c.retired.is_(False))
        )
        rows = {r.id: dict(r._mapping) for r in found.fetchall()}
        columns: dict[int, dict[str, dict]] = {table_id: {} for table_id in rows}
        held = await conn.execute_core(
            select(table_columns)
            .where(table_columns.c.table_id.in_(list(rows)))
            .order_by(table_columns.c.id)
        )
        for c in held.fetchall():
            columns[c.table_id][c.column_name] = dict(c._mapping)
        transforms, commands = await _applied(conn)
        table_map, may_name = _names(rows.values())
        views = {
            t: row
            for t, row in rows.items()
            if row["source_id"] == DERIVED_SOURCE_ID and row["view_sql"] is not None
        }
        from provisa.compiler.ontology_classes import whole_body

        read = await _classes(conn, [also, *(row["view_sql"] for row in views.values())])
        classes = {name: whole_body(row) for name, row in read.items()}
        model = cls(
            conn,
            rows,
            columns,
            table_map,
            may_name,
            transforms,
            commands,
            await _related(conn),
            *await _roles(conn),
            classes,
        )
        for table_id, row in views.items():
            if is_entity_view(row) or owned_kind(row) is not None:
                if row["materialize"]:
                    model.owned.add(table_id)
                continue
            model.definitions[table_id] = defined_sql(row)
            if row["materialize"] and not stored_alone(row, transforms, commands):
                model.ruled_alone.add(table_id)
        return model

    def named(self, table: exp.Table) -> set[int]:
        """The registered tables the reference ``table`` may name."""
        return self.may_name.get(_said(table), set())

    def behind(self, table_id: int, own: Collection[int] = ()) -> set[int]:
        """Every registered table the definition of view ``table_id`` reads, through the other views
        not among ``own``."""
        return self._read_by(self.definitions[table_id], own)[0]

    def awaited(self, table_id: int) -> set[str]:
        """The names view ``table_id`` reads, itself or through another view, that no registered
        table has yet."""
        return self._read_by(self.definitions[table_id])[1]

    def called(self, table_id: int) -> set[str]:
        """The calls view ``table_id`` reads the rows of, itself or through another view, that are
        of nothing the model governs: what they give is told by no column."""
        return self._read_by(self.definitions[table_id])[2]

    def depth(self, table_id: int) -> tuple[int, int]:
        """What puts a view after every view it reads."""
        of = self.definitions.get(table_id)
        return (0 if of is None else len(self._read_by(of)[0])), table_id

    def domains_behind(self, definition: str, own: Collection[int]) -> set[str]:
        """The domains of every table read by ``definition``, through the views not among ``own``."""
        return {self.rows[t]["domain_id"] for t in self._read_by(definition, own)[0]}

    def addresses(self, tables: Iterable[int]) -> list[list[str]]:
        """What the ``tables`` are named by in every environment of the org."""
        return sorted(list(_address(self.rows[t])) for t in tables)

    def read_since(self, table_id: int, columns: Mapping[str, Held]) -> bool:
        """Whether view ``table_id`` reads a table it did not when one of its ``columns`` was given
        its rules: an ontology Class one was bound to, a name another took."""
        read = {tuple(a) for a in self.addresses(self.behind(table_id))}
        return any(
            held.record is not None
            and not held.record["awaits"]
            and not read <= {tuple(a) for a in held.record["reads"]}
            for held in columns.values()
        )

    def authors(self, columns: Mapping[str, Held]) -> list[list[str] | None]:
        """The roles acted as by each who saved one of a view's ``columns`` as recorded."""
        found: list[list[str] | None] = []
        for held in columns.values():
            if held.record is not None and held.record["author"] not in found:
                found.append(held.record["author"])
        return found or [None]

    def out_of_reach(self, authors: Iterable[list[str] | None], of: set[str]) -> set[str]:
        """The domains among ``of`` one of the ``authors`` may change nothing in, as a save asks
        (``capabilities.require_domain``)."""
        from provisa.core import domain_policy
        from provisa.core.env_authority import may_change_domain
        from provisa.security.rights import domain_access_for_claims

        if domain_policy.single_domain():
            return set()
        reached = [
            sorted(domain_access_for_claims(author, self.roles))
            for author in authors
            if author is not None
        ]
        return {d for d in of if not all(may_change_domain(access, d) for access in reached)}

    def _read_by(
        self, definition: str, own: Collection[int] = ()
    ) -> tuple[set[int], set[str], set[str]]:
        """The registered tables ``definition`` reads, through the views not among ``own``; the
        names it reads that none has; and why each other read of rows it makes is of nothing the
        model governs: a command that is no code command, a file the engine reads."""
        from provisa.compiler.cte_utils import physical_tables
        from provisa.compiler.sql_validator import ungoverned_reads
        from provisa.compiler.view_expand import parsed_view

        read: set[int] = set()
        unknown: set[str] = set()
        called: set[str] = set()
        commands = {name.lower() for name in self.commands}

        def governed(table: exp.Table) -> bool:
            said = _said(table)
            return said in self.classes or said in commands or bool(self.named(table))

        ahead, classes = [definition], set()
        while ahead:
            tree = parsed_view(ahead.pop())
            called |= set(ungoverned_reads(tree, governed))
            for table in physical_tables(tree):
                said = _said(table)
                if said in self.classes:
                    if said not in classes:
                        classes.add(said)
                        ahead.append(self.classes[said])
                elif found := self.named(table):
                    through = found - read - set(own)
                    ahead += [self.definitions[t] for t in through if t in self.definitions]
                    read |= found
                elif isinstance(table.this, exp.Identifier):  # else a call of what is no table
                    unknown.add(said)
        return read, unknown, called

    def record_of(self, origin: _Origin) -> dict[str, Any]:
        """The record of rules copied from ``origin``: each source column by its table's address,
        which every environment of the org holds it by, a computed one with those it is computed
        from; and how the column is written, a computed source column's own expression included."""
        written = set(origin.written)

        def named(columns: frozenset[_Column]) -> list[list[str]]:
            found = set(columns)
            for t, c in columns:
                if t in self.rows and (computed := self.computed((t, c))) is not None:
                    found |= {(t, i.name) for i in computed.find_all(exp.Column)}
                    text = repr((_address(self.rows[t]), c, computed.sql(dialect="postgres")))
                    written.add(hashlib.sha256(text.encode()).hexdigest()[:32])
            return sorted([*_address(self.rows[t]), c] for t, c in found if t in self.rows)

        return {
            "sources": named(origin.given),
            "tested": named(origin.tested),
            "written": sorted(written),
            "carried": origin.carried,
            "awaits": [],
        }

    def of_record(
        self, record: dict[str, Any] | None, origin: _Origin, *, exact: bool = False
    ) -> bool:
        """Whether the rules ``record`` is of were copied from ``origin``: from each source column
        of it, by the expression it is, and, ``exact``, from no other."""
        if record is None or record["awaits"]:
            return False
        read = self.record_of(origin)

        def held(of: dict[str, Any], part: str) -> set[Any]:
            return {tuple(s) if isinstance(s, list) else s for s in of[part]}

        return record["carried"] == read["carried"] and all(
            held(read, part) == held(record, part)
            if exact
            else held(read, part) <= held(record, part)
            for part in ("sources", "tested", "written")
        )

    def computed(self, column: _Column) -> exp.Expr | None:
        """The expression of the computed column ``column`` over the stored ones (REQ-2378); None
        for a stored one."""
        from provisa.compiler.computed_expand import expanded

        table_id, name = column
        row = self.rows[table_id]
        of_table = expanded(
            row["table_name"], row["computed_columns"], list(self.columns[table_id])
        )
        return next((expression for computed, expression in of_table if computed == name), None)

    def inputs(self, column: _Column) -> frozenset[_Column] | None:
        """The stored columns the computed column ``column`` is computed from (REQ-2378); None for
        a stored one."""
        if (expression := self.computed(column)) is None:
            return None
        return frozenset((column[0], c.name) for c in expression.find_all(exp.Column))


async def _related(conn: "Connection") -> set[tuple[_Column, _Column]]:
    """The column pairs a role may relate rows by without reading them
    (``sql_validator.relationship_keys``), both ways: those of the relationships served, a
    junction's as its two hops and its ends (REQ-1586), a composite key's in order."""
    from provisa.api.admin.db_queries import fetch_relationships
    from provisa.compiler.sql_types import key_list

    out: set[tuple[_Column, _Column]] = set()
    for r in await fetch_relationships(conn):
        if r["target_table_id"] is None or r["target_column"] is None:
            continue  # of a command
        if r["source_json_key"] is not None:
            continue  # by a part of the column
        source = (r["source_table_id"], r["source_column"])
        target = (r["target_table_id"], r["target_column"])
        hops = [(source, target)]
        if (via := r["via_table_id"]) is not None:
            hops += [
                (source, (via, r["via_source_column"])),
                ((via, r["via_target_column"]), target),
            ]
        for (one, its), (other, others) in hops:
            for a, b in zip(key_list(its), key_list(others)):
                out |= {((one, a), (other, b)), ((other, b), (one, a))}
    return out


async def _roles(conn: "Connection") -> tuple[dict[str, dict], dict[str, list[str]]]:
    """The roles as the model's build expands them (api.app): each with its own domain access kept
    beside that of the domain tree and of the roles it descends from; and each one's chain."""
    from provisa.core.repositories import role
    from provisa.security import domain_tree
    from provisa.security.inheritance import flatten_role_dicts, role_chains, with_own_domains

    found = await conn.execute_core(select(domains.c.id, domains.c.parent_domain_id))
    parents = domain_tree.parent_map(dict(r._mapping) for r in found.fetchall())
    stored = await role.list_all(conn)
    roles = domain_tree.flatten_role_domains(with_own_domains(stored), parents)
    return {r["id"]: r for r in flatten_role_dicts(roles)}, role_chains(stored)


def name_said(table: exp.Table) -> str:
    """The name the reference ``table`` is written with, qualified as it is: a search table's, or
    one read at a time, is that its arguments follow. Empty for one that names nothing."""
    name = table.this.name if isinstance(table.this, exp.Anonymous) else table.name
    return ".".join(p for p in (table.catalog, table.db, name) if p) if name else ""


def _said(table: exp.Table) -> str:
    return name_said(table).lower()


async def _classes(conn: "Connection", texts: Iterable[str]) -> dict[str, dict]:
    """Each ontology Class by the name it is read by, where one of ``texts`` may name one."""
    from provisa.api._ontology_classes import read_class_tables
    from provisa.compiler.ontology_classes import class_view_key
    from provisa.core.repositories import table as table_repo
    from provisa.security.rights import ONTOLOGY_DOMAIN_ID

    if not any(ONTOLOGY_DOMAIN_ID in text.lower() for text in texts):
        return {}
    classes, _refused = await read_class_tables(conn, await table_repo.list_all(conn))
    return {class_view_key(row).lower(): row for row in classes}


@dataclass
class _Copier:
    """The columns due (:func:`copy_source_rules`), and the rules of what they come from."""

    model: _Model
    due: _Due
    #: The views' columns as stored now, and as the registration began (:func:`stored_rules`).
    now: Stored
    before: Stored
    #: The views a configuration loaded declares, whose columns' masks it states.
    stating: Collection[int | None]
    #: Where each column is copied from: through the views with no rules of their own.
    read: "_Origins"
    ruled: Mapping[Any, tuple]
    settled: set[int] = field(default_factory=set)

    @classmethod
    async def of(
        cls,
        model: _Model,
        due: _Due,
        now: Stored,
        before: Stored,
        *,
        stating: Collection[int | None],
    ) -> "_Copier":
        from provisa.core.repositories import column_rule
        from provisa.security.column_rules import with_computed_rules

        through = {t: sql for t, sql in model.definitions.items() if t not in due.own}
        return cls(
            model,
            due,
            now,
            before,
            stating,
            _Origins(model, through),
            with_computed_rules(await column_rule.ruled_columns(model.conn), model.rows.values()),
        )

    @property
    def chains(self) -> dict[str, list[str]]:
        return self.model.chains

    @property
    def roles(self) -> dict[str, dict]:
        return self.model.roles

    def chain_of(self, role_id: str) -> list[str]:
        """A role with its ancestors; a list may name a role since deleted, which has none."""
        return self.chains.get(role_id, [role_id])

    async def settle(self, table_id: int) -> None:
        """Store what the columns due of view ``table_id`` start with, once."""
        from provisa.core.repositories import table as table_repo
        from provisa.security.copied_masks import hidden_roles_removed

        if table_id in self.settled:
            return
        self.settled.add(table_id)
        if table_id not in self.due.columns:
            return
        origins = await self.read.of(table_id)
        # Its rows tell every reader of a table it reads that the table has them.
        unseen = frozenset().union(
            *(self._hidden_whole(t) for t in self.model.behind(table_id, self.due.own))
            if table_id in self.model.definitions
            else ()
        )
        for name, (masks_due, readers_due) in self.due.columns[table_id].items():
            column = self.model.columns[table_id][name]
            origin = origins[name]
            sources = origin.given | origin.tested
            for source in sorted({source for source, _name in sources}):
                await self.settle(source)
            values: dict[str, Any] = {}
            hidden: frozenset[str] = frozenset()
            if masks_due:
                masks, hidden = self._started(table_id, column, origin)
                if masks != _bare(column["masks"]):
                    values["masks"] = await self._stamped(table_id, column, masks)
            elif (table_id, name) in self.due.retyped:
                masks, hidden = self._of_key(column, self._fitted(column, _bare(column["masks"])))
                if masks != _bare(column["masks"]):
                    values["masks"] = await self._stamped(table_id, column, masks)
            if readers_due:
                hidden = hidden.union(
                    unseen,
                    *(self._hidden(s) for s in sources),
                    # The number of its rows tells of them, which no mask of a column covers: a
                    # statement so filtered is refused who reads them masked (V005).
                    *(self._masked_for(s) for s in origin.filtering),
                )
            readers = hidden_roles_removed(column["visible_to"], hidden, self.chains)
            if readers != column["visible_to"]:
                values["visible_to"] = readers
            if table_id in self.due.records:
                held = self.now.columns[table_id][name].record
                now = _bare(values.get("masks", column["masks"]))
                given = (held or {}).get("masks", [])
                # What it was given is still that, in the type it has now.
                as_given = "masks" in values and _bare(column["masks"]) == given
                copied = now if masks_due or as_given else given
                record = {**self.due.records[table_id][name], "masks": copied}
                if record != held:
                    values["rules_from"] = record
            if values:
                column.update(values)
                await table_repo.update_column_values(self.model.conn, table_id, name, values)

    def _fitted(self, column: dict, masks: list[dict]) -> list[dict]:
        """``masks`` for the type of ``column``: complete for whoever one does not fit is of."""
        from provisa.security.copied_masks import SourceMasks, copied_masks

        data_type = column["data_type"]
        read = [SourceMasks(tuple(masks), data_type)]
        fitted = _bare(copied_masks(read, data_type, carried=True, chain_of=self.chain_of))
        return masks if fitted == masks else fitted

    def _started(
        self, table_id: int, column: dict, origin: _Origin
    ) -> tuple[list[dict], frozenset[str]]:
        """The mask list ``column`` starts with, and the roles it is hidden from instead: those a
        key that cannot be masked as NULL would be completely masked for."""
        from provisa.security.copied_masks import SourceMasks, copied_masks, stated_over

        data_type = column["data_type"]
        given, tested = (
            [m for s in sorted(of) if (m := self._masks(s)) is not None]
            for of in (origin.given, origin.tested)
        )
        of_sources = copied_masks(
            given, data_type, carried=origin.carried, chain_of=self.chain_of, tested=tested
        )
        held = self.before.columns.get(table_id, {}).get(column["column_name"])
        own = _bare(column["masks"])
        if held is not None and table_id not in self.stating and _bare(held.masks) == own:
            if own == (held.record or {}).get("masks"):
                own = []  # what it was given of the source column it was read from before
            # Set on it by its owner: a definition changed under it lifts none of it.
            both = [SourceMasks(tuple(own), data_type), SourceMasks(tuple(of_sources), data_type)]
            started = copied_masks(both, data_type, carried=True, chain_of=self.chain_of)
        else:  # the registration states them
            stated = SourceMasks(tuple(own), data_type)
            started = stated_over(stated, of_sources, chain_of=self.chain_of)
        alone = copied_masks(
            [SourceMasks(tuple(own), data_type)], data_type, carried=True, chain_of=self.chain_of
        )
        return self._of_key(column, own if started == alone else _bare(started))

    def _of_key(self, column: dict, started: list[dict]) -> tuple[list[dict], frozenset[str]]:
        """``started``, the masks of ``column``, and the roles a key is hidden from instead."""
        from provisa.security.masking import (
            MaskingValidationError,
            resolve,
            rule_of,
            validate_masking_rule,
        )

        data_type = column["data_type"]
        if not column["is_primary_key"]:
            return started, frozenset()
        try:
            for entry in started:
                if entry["mask"] is not None:
                    validate_masking_rule(rule_of(entry["mask"]), "", data_type, False)
        except MaskingValidationError:
            masked = {r for r, chain in self.chains.items() if resolve(started, chain, data_type)}
            return [], frozenset(masked)
        return started, frozenset()

    async def _stamped(self, table_id: int, column: dict, masks: list[dict]) -> list[dict]:
        """``masks`` as a save stores them, each entry with its why (REQ-2094): the registration's
        own where it stated the entry, the one the column held where it held the entry already (a
        configuration loaded again decides nothing anew), else stamped as this change's."""
        from provisa.judgments.evidence import evidence
        from provisa.judgments.why import stamp_for

        name = column["column_name"]
        row = self.model.rows[table_id]
        was = self.before.columns.get(table_id, {}).get(name)
        held = [] if was is None else was.masks
        address = {k: row[k] for k in ("source_id", "schema_name", "table_name")}
        out: list[dict] = []
        for i, entry in enumerate(masks):
            known = next((m for m in [*column["masks"], *held] if _bare([m]) == [entry]), None)
            out.append(
                known
                or {
                    **entry,
                    "why": await stamp_for(
                        self.model.conn,
                        None,
                        None,
                        changed=True,
                        where=f"{row['table_name']}.{name} mask entry {i + 1}",
                        evidence=lambda: evidence(self.model.conn, None, address, name),
                    ),
                }
            )
        return out

    # --- a source column's own rules ---

    def _masks(self, column: _Column) -> Any:
        """The masks ``column`` is read through; None for one no longer registered, whose rules
        went with it."""
        from provisa.security.column_rules import floor_entries
        from provisa.security.copied_masks import SourceMasks, copied_masks

        table_id, name = column
        if table_id not in self.model.rows:
            return None
        rules = self.ruled.get(("column", table_id, name), ())
        held = self.model.columns[table_id].get(name)
        if held is not None:
            return SourceMasks((*_bare(held["masks"]), *floor_entries(rules)), held["data_type"])
        inputs = self.model.inputs(column)
        if inputs is None:
            return None
        of = [m for i in sorted(inputs) if (m := self._masks(i)) is not None]
        # Every mask on it is a complete one, whatever its type: written as text's.
        masks = copied_masks(of, "varchar", carried=False, chain_of=self.chain_of)
        return SourceMasks((*masks, *floor_entries(rules)), "varchar")

    def _masked_for(self, column: _Column) -> frozenset[str]:
        """The roles ``column`` is read masked by."""
        from provisa.security.masking import resolve

        if (held := self._masks(column)) is None:
            return frozenset()
        masks = list(held.masks)
        return frozenset(r for r, c in self.chains.items() if resolve(masks, c, held.data_type))

    def _hidden_whole(self, table_id: int) -> frozenset[str]:
        """The roles every column of table ``table_id`` is hidden from (:meth:`_hidden`)."""
        columns = [self._hidden((table_id, name)) for name in self.model.columns[table_id]]
        return columns[0].intersection(*columns[1:]) if columns else frozenset()

    def _hidden(self, column: _Column) -> frozenset[str]:
        """The roles ``column`` is hidden from: served another column of its table, or reaching
        its domain, and not served this one; or named, itself or an ancestor, by a hide rule. One
        its table's domain alone keeps from it is none of them."""
        from provisa.security.column_rules import HIDE
        from provisa.security.inheritance import holds_entry
        from provisa.security.rights import reaches_domain, reads_data, served_roles

        table_id, name = column
        if table_id not in self.model.rows:
            return frozenset()

        def readers(held: Iterable[dict]) -> set[str]:
            entries = {e for c in held for e in c["visible_to"]}
            return {
                r for r, chain in self.chains.items() if any(holds_entry(e, chain) for e in entries)
            }

        ruled = {
            r.role_id for r in self.ruled.get(("column", table_id, name), ()) if r.action == HIDE
        }
        hidden = {r for r, chain in self.chains.items() if ruled & set(chain)}
        held = self.model.columns[table_id].get(name)
        if held is not None:
            hidden |= readers(self.model.columns[table_id].values()) - readers([held])
            domain = self.model.rows[table_id]["domain_id"]
            reaching = {
                r
                for r, role in self.roles.items()
                if reads_data(role["capabilities"])
                and reaches_domain(role["domain_access"], domain)
            }
            hidden |= reaching - served_roles(self.roles, self.chains, domain, held)
        else:
            hidden |= frozenset().union(*(self._hidden(i) for i in self.model.inputs(column) or ()))
        return frozenset(hidden)


class _Origins:
    """Where the columns of the views are read from, through the views ``through`` (each one's
    definition by its id); a view that is not among them is a table read as it is."""

    def __init__(self, model: _Model, through: Mapping[int, str]) -> None:
        from provisa.compiler.view_expand import view_key

        self.model, self.through = model, through
        self.views = {
            view_key(model.rows[t]["schema_name"], model.rows[t]["table_name"]): sql
            for t, sql in through.items()
        } | model.classes
        self.found: dict[int, dict[str, _Origin]] = {}

    async def of(self, table_id: int) -> dict[str, _Origin]:
        """Each column of view ``table_id`` with where it comes from."""
        if table_id not in self.found:
            self.found[table_id] = {}  # an entity's names may be read from a view over its own
            self.found[table_id] = await self._origins(table_id)
        return self.found[table_id]

    async def _fed(self, columns: frozenset[_Column]) -> _Origin:
        """``columns``, which an entity's build reads by name, with those each is read from where
        its table is a view read through; and whether each is held as it is."""
        out = _Origin(columns)
        for column in columns:
            if column[0] not in self.through:
                continue
            for table_id, name in self.model.inputs(column) or {column}:
                out = replace(out, carried=out.carried and name == column[1])
                if (origin := (await self.of(table_id)).get(name)) is not None:
                    out = out.fed(origin)
        return out

    async def _origins(self, table_id: int) -> dict[str, _Origin]:
        from provisa.mv.transform_view_rules import Telling, output_lineage, told_by_column

        golden = await self._golden_origins(table_id)
        if golden is not None:
            return golden
        sql = defined_sql(self.model.rows[table_id])
        relation = output_lineage(
            sql,
            self.model.table_map,
            self._published,
            self._read_as,
            self.views,
            self.model.transforms,
            self.model.commands,
            telling=Telling(lambda t: _address(self.model.rows[t]), self.model.related),
        )
        out: dict[str, _Origin] = {}
        for name, told in told_by_column(list(self.model.columns[table_id]), relation).items():
            origin = _Origin(
                told.given,
                told.tested,
                not told.computed,
                frozenset(told.expression),
                told.placed,
                told.filtering,
            )
            for source in told.given:
                origin = origin.fed(await self._of_entity(source))
            for source in told.tested:
                more = await self._of_entity(source)
                every = more.given | more.tested
                origin = origin.fed(
                    replace(
                        more,
                        given=frozenset(),
                        tested=every,
                        carried=True,
                        filtering=every if source in told.filtering else frozenset(),
                    )
                )
            out[name] = origin
        return out | self._version_times(table_id, {o.name for o in relation.outputs}, out)

    def _version_times(
        self,
        table_id: int,
        given: set[str],
        origins: Mapping[str, _Origin],
    ) -> dict[str, _Origin]:
        """The origins of the times a bitemporal view answers beside what its definition gives
        (REQ-2064), registered with it: each is read from the view's own valid or recorded time."""
        from provisa.mv.bitemporal import READ_COLUMNS, RECORDED_AT

        row = self.model.rows[table_id]
        if not row["business_key"]:
            return {}
        return {
            name: origins[row["recorded_time" if name == RECORDED_AT else "valid_time"]]
            for name in READ_COLUMNS
            if name in origins and name not in given
        }

    def _published(self, table_id: int) -> dict[str, str]:
        """Each name a star over table ``table_id`` gives a column, to that column."""
        from provisa.compiler.naming import apply_sql_name

        named = {
            c["alias"] or apply_sql_name(name): name
            for name, c in self.model.columns[table_id].items()
        }
        computed = self.model.rows[table_id]["computed_columns"]
        return named | {apply_sql_name(c["name"]): c["name"] for c in computed}

    def _read_as(self, table_id: int, column: exp.Expr) -> str:
        """The column of table ``table_id`` the reference ``column`` reads."""
        published, name = self._published(table_id), column.name
        if name in published:
            return published[name]
        if name in published.values():
            return name
        folded = {said.lower(): c for said, c in published.items()}
        return folded.get(name.lower(), name)

    # --- entities ---

    async def _golden_origins(self, table_id: int) -> dict[str, _Origin] | None:
        """The origins of an adopted golden record's columns (REQ-2281), each a value of its
        entity: its definition folds the values table, which holds every value of it in one
        column. None for any other view, and for one whose definition is no longer the record's."""
        from provisa.compiler.view_expand import parsed_view
        from provisa.entities import golden
        from provisa.entities.groundings import entity_sources
        from provisa.entities.served import HUB, VALUES, golden_table, view_of

        row = self.model.rows[table_id]
        if row["golden_record"] is None:
            return None
        entity = row["golden_record"]["entity"]
        names = self.model.columns[table_id]
        record = [
            c
            for c in golden.record_columns(entity, await entity_sources(self.model.conn, entity))
            if c.name in names
        ]
        if parsed_view(golden.record_sql(entity, record)) != parsed_view(defined_sql(row)):
            return None
        read = {
            view.kind: t
            for t, r in self.model.rows.items()
            if (view := view_of(r)) is not None and view.key == entity
        }
        out: dict[str, _Origin] = {}
        for name in names:
            origin = await self._fed_view(golden_table(entity), name)
            # The column of the hub or values view it is read from, with what a steward set on it.
            on_hub = name in ("hub_key", "display_name")
            own = (read[HUB], name) if on_hub else (read[VALUES], "value")
            out[name] = replace(origin, given=origin.given | {own})
        return out

    async def _of_entity(self, column: _Column) -> _Origin:
        """What ``column`` holds of the sources of an entity, where its table is an entity view;
        nothing, unchanged, where it is any other's."""
        from provisa.entities.served import view_of

        view = view_of(self.model.rows[column[0]])
        return _Origin() if view is None else await self._fed_view(view, column[1])

    async def _fed_view(self, view: "ServedTable", name: str) -> _Origin:
        """:meth:`_of_view`, through the views its sources are columns of."""
        sources, carried = await self._of_view(view, name)
        fed = await self._fed(sources)
        return replace(fed, carried=carried and fed.carried)

    async def _of_view(self, view: "ServedTable", name: str) -> tuple[frozenset[_Column], bool]:
        """The source columns column ``name`` of entity view ``view`` is filled from, and whether
        it holds one's value as it is."""
        from provisa.entities.golden import value_column
        from provisa.entities.groundings import entity_sources
        from provisa.entities.model import ATTRIBUTE_ROLE, KEY_ROLE
        from provisa.entities.served import EDGES, GOLDEN, HUB, LINKS
        from provisa.entities.text.scope import load_targets

        if view.kind != GOLDEN and name not in _HOLDING[view.kind]:
            return frozenset(), True
        if view.kind in (LINKS, EDGES):
            fed = [s for s in await entity_sources(self.model.conn) if s["domain_id"] == view.key]
            texts = {
                (t.table_id, t.column_name)
                for t in await load_targets(self.model.conn)
                if t.domain_id == view.key
            }
            keys = {(s["table_id"], k) for s in fed for k in s["key_columns"]}
            return _fed_by(fed) | keys | texts, False
        fed = await entity_sources(self.model.conn, view.key)
        if view.kind == GOLDEN:
            if name == "hub_key":
                return frozenset(), True
            of = [
                s
                for s in fed
                if s["role"] in ("identifier", ATTRIBUTE_ROLE, KEY_ROLE)
                and value_column(s["role"], s["key_space"]) == name
            ]
            if name not in ("display_name", "aliases"):
                return _fed_by(of), True
        elif view.kind != HUB:
            return _fed_by(fed) | await self._names_of(view.key, fed), False
        return await self._names_of(view.key, fed), name == "display_name"

    async def _names_of(self, entity: str, fed: list[dict]) -> frozenset[_Column]:
        """Every column ``entity``'s names are read from: those declared a name or an alias, its
        alias lists, the texts it may be found in, and any its builds read a name from before."""
        from provisa.entities.governance import entity_value_sources
        from provisa.entities.store import get_entity
        from provisa.entities.text.scope import load_targets

        read = {(t.table_id, t.column_name) for t in await load_targets(self.model.conn)}
        # None: declared before its entity is, or of a type no text has been found to name yet.
        if (held := await get_entity(self.model.conn, entity)) is not None:
            read = read.union(*entity_value_sources(held, fed, self.model.rows).values())
        others = _fed_by(s for s in fed if s["role"] not in _NAME_ROLES)
        return _fed_by(s for s in fed if s["role"] in _NAME_ROLES) | (read - others)


def _fed_by(sources: Iterable[Mapping[str, Any]]) -> frozenset[_Column]:
    """The columns ``sources`` (``groundings.entity_sources`` rows) read: each its own and, for an
    attribute read through a lookup, the lookup's."""
    out: set[_Column] = set()
    for s in sources:
        out.add((s["table_id"], s["column_name"]))
        if s["lookup"] is not None:
            out.add((s["lookup"]["table_id"], s["lookup"]["column_name"]))
    return frozenset(out)
