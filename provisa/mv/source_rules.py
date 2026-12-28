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

Run in the transaction that registers the view, after its rows are written. Each column holds the
record of it (``table_columns.rules_from``): the source columns its rules were copied from, the
masks they gave it, and what the configuration file that declares it, if one does, states. From
then on they are the owner's to change, and nothing done at a source follows. A column with no
record, or one that has since come to be read from another source column, is due its rules. Until
every column of a view has them the view is not judged by its own rules but by its sources'
(:func:`judged_by_their_own`), as a plain one is: so is a view made before there was a record,
until it is made again, and one whose definition names a table not registered yet, until it is."""

# Requirements: REQ-1922, REQ-2059, REQ-2163, REQ-2278, REQ-2281

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import select
from sqlglot import exp

from provisa.core.models import DERIVED_SOURCE_ID
from provisa.core.schema_org import registered_tables, table_columns, tracked_functions

if TYPE_CHECKING:
    from provisa.core.database import Connection
    from provisa.core.models import Table
    from provisa.entities.served import ServedTable

#: A registered column: its table's id and its name.
_Column = tuple[int, str]
#: Where a column comes from: source columns, and whether it holds one's values as they are.
_Origin = tuple[frozenset[_Column], bool]


class Held(NamedTuple):
    """A view's column as stored: its mask list, its readers, and the record of what its rules
    were copied from; None where they never were."""

    masks: list[dict]
    readers: list[str]
    record: dict[str, Any] | None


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
        held = Held(r.masks, r.visible_to, r.rules_from)
        out.columns.setdefault(r.table_id, {})[r.column_name] = held
    return out


def _copied(record: dict[str, Any] | None) -> bool:
    """Whether ``record`` is of rules copied, not of a table waited for."""
    return record is not None and not record["awaits"]


async def judged_by_their_own(conn: "Connection") -> set[int]:
    """The materialized views judged by their own rules alone: those whose every column has had its
    rules copied, from the source columns it is read from now."""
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
            # A source removed since took none of the rules copied from it.
            if not model.awaited(table_id):
                origins = await read.of(table_id)
                if any(
                    not model.of_record(held.record, origins[name])
                    for name, held in stored.columns[table_id].items()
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
) -> None:
    """Give each column due them its sources' masks and role restrictions: those of the views
    registered, and those of any other view whose rules were copied before and that a table or a
    plain view registered now gives another source. ``before``: :func:`stored_rules` as the
    registration began. ``only``: the one table registered. ``declared``: those of a configuration
    loaded, which writes a view's columns as its file states them: one whose masks (or readers) it
    changed starts again from the sources', beside what the file states."""
    from provisa.entities.reading import one_reading

    now = await stored_rules(conn)
    if only is not None and only not in now.columns:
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
        due = await _due(model, read, now, before, saved, whole=declared is not None)
        copier = await _Copier.of(
            model, due, now, before, stating=saved if declared is not None else ()
        )
        for table_id in due.columns:
            await copier.settle(table_id)


@dataclass
class _Due:
    """What a registration has to copy."""

    #: Each view's columns due, with whether its masks are and its readers.
    columns: dict[int, dict[str, tuple[bool, bool]]] = field(default_factory=dict)
    #: The views judged by their own rules once they are copied.
    own: set[int] = field(default_factory=set)
    #: The record each column copied is given.
    records: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)


async def _due(
    model: "_Model",
    read: "_Origins",
    now: Stored,
    before: Stored,
    saved: set[int | None],
    *,
    whole: bool,
) -> _Due:
    """The columns due their rules, those of the views ``saved`` first. ``whole``: a configuration
    is loaded."""
    from provisa.core.repositories import table as table_repo

    due = _Due()
    for table_id, columns in now.columns.items():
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
        if awaited := model.awaited(table_id):
            waits = table_id in saved or bool(saved & model.behind(table_id) & now.columns.keys())
            if waits:
                await table_repo.update_column_values(
                    model.conn, table_id, list(columns), {"rules_from": {"awaits": sorted(awaited)}}
                )
            elif all(_copied(held.record) for held in columns.values()):
                due.own.add(table_id)
            continue
        due.own.add(table_id)
        origins = await read.of(table_id)
        for name, held in columns.items():
            record = held.record if name in was or table_id not in saved else None
            filed = {"masks": _bare(held.masks), "readers": held.readers}
            stated = filed if whole and table_id in saved else (held.record or {}).get("stated")
            if not model.of_record(record, origins[name], exact=table_id in saved):
                needed = (True, True)
            elif not whole or table_id not in saved:
                continue
            elif record is not None and record.get("stated") == filed:
                # The file states of it what it did before: what its owner made of it since stays.
                kept = {"masks": was[name].masks, "visible_to": was[name].readers}
                if any(model.columns[table_id][name][k] != v for k, v in kept.items()):
                    model.columns[table_id][name].update(kept)
                    await table_repo.update_column_values(model.conn, table_id, name, kept)
                continue
            else:
                needed = _changed(held, was.get(name), whole)
            due.columns.setdefault(table_id, {})[name] = needed
            due.records.setdefault(table_id, {})[name] = {
                **model.record_of(origins[name]),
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
    async def read(cls, conn: "Connection") -> "_Model":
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

        read = await _classes(conn, [row["view_sql"] for row in views.values()])
        classes = {name: whole_body(row) for name, row in read.items()}
        model = cls(conn, rows, columns, table_map, may_name, transforms, commands, classes)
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

    def behind(self, table_id: int) -> set[int]:
        """Every registered table the definition of view ``table_id`` reads, through other views."""
        return self._read_by(self.definitions[table_id])[0]

    def awaited(self, table_id: int) -> set[str]:
        """The names view ``table_id`` reads, itself or through another view, that no registered
        table has yet."""
        return self._read_by(self.definitions[table_id])[1]

    def _read_by(self, definition: str) -> tuple[set[int], set[str]]:
        from provisa.compiler.cte_utils import physical_tables
        from provisa.compiler.view_expand import parsed_view

        read: set[int] = set()
        unknown: set[str] = set()
        ahead, classes = [definition], set()
        while ahead:
            for table in physical_tables(parsed_view(ahead.pop())):
                said = _said(table)
                if said in self.classes:
                    if said not in classes:
                        classes.add(said)
                        ahead.append(self.classes[said])
                elif found := self.named(table):
                    ahead += [self.definitions[t] for t in found - read if t in self.definitions]
                    read |= found
                elif isinstance(table.this, exp.Identifier):  # else a call of what is no table
                    unknown.add(said)
        return read, unknown

    def record_of(self, origin: _Origin) -> dict[str, Any]:
        """The record of rules copied from ``origin``: each source column by its table's address,
        which every environment of the org holds it by."""
        sources, carried = origin
        return {
            "sources": sorted([*_address(self.rows[t]), c] for t, c in sources if t in self.rows),
            "carried": carried,
            "awaits": [],
        }

    def of_record(
        self, record: dict[str, Any] | None, origin: _Origin, *, exact: bool = False
    ) -> bool:
        """Whether the rules ``record`` is of were copied from ``origin``: from each source column
        of it, and, ``exact``, from no other."""
        if record is None or record["awaits"]:
            return False
        read = self.record_of(origin)
        given = {tuple(s) for s in read["sources"]}
        copied = {tuple(s) for s in record["sources"]}
        return record["carried"] == read["carried"] and (
            given == copied if exact else given <= copied
        )

    def inputs(self, column: _Column) -> frozenset[_Column] | None:
        """The stored columns the computed column ``column`` is computed from (REQ-2378); None for
        a stored one."""
        from provisa.compiler.computed_expand import expanded

        table_id, name = column
        row = self.rows[table_id]
        for computed, expression in expanded(
            row["table_name"], row["computed_columns"], list(self.columns[table_id])
        ):
            if computed == name:
                return frozenset((table_id, c.name) for c in expression.find_all(exp.Column))
        return None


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
    chains: dict[str, list[str]]
    roles: dict[str, dict]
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
        from provisa.core.repositories import column_rule, role
        from provisa.security.column_rules import with_computed_rules
        from provisa.security.inheritance import flatten_role_dicts, role_chains

        through = {t: sql for t, sql in model.definitions.items() if t not in due.own}
        roles = await role.list_all(model.conn)
        return cls(
            model,
            due,
            now,
            before,
            stating,
            _Origins(model, through),
            with_computed_rules(await column_rule.ruled_columns(model.conn), model.rows.values()),
            role_chains(roles),
            {r["id"]: r for r in flatten_role_dicts(roles)},
        )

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
        for name, (masks_due, readers_due) in self.due.columns[table_id].items():
            column = self.model.columns[table_id][name]
            sources, carried = origins[name]
            for source in sorted({source for source, _name in sources}):
                await self.settle(source)
            values: dict[str, Any] = {}
            hidden: frozenset[str] = frozenset()
            if masks_due:
                masks, hidden = self._started(table_id, column, sources, carried)
                if masks != _bare(column["masks"]):
                    values["masks"] = await self._stamped(table_id, column, masks)
            if readers_due:
                hidden = hidden.union(*(self._hidden(s) for s in sources))
            readers = hidden_roles_removed(column["visible_to"], hidden, self.chains)
            if readers != column["visible_to"]:
                values["visible_to"] = readers
            if table_id in self.due.records:
                held = self.now.columns[table_id][name].record
                copied = (
                    _bare(values.get("masks", column["masks"]))
                    if masks_due
                    else ((held or {}).get("masks", []))
                )
                record = {**self.due.records[table_id][name], "masks": copied}
                if record != held:
                    values["rules_from"] = record
            if values:
                column.update(values)
                await table_repo.update_column_values(self.model.conn, table_id, name, values)

    def _started(
        self, table_id: int, column: dict, sources: Iterable[_Column], carried: bool
    ) -> tuple[list[dict], frozenset[str]]:
        """The mask list ``column`` starts with, and the roles it is hidden from instead: those a
        key that cannot be masked as NULL would be completely masked for."""
        from provisa.security.copied_masks import SourceMasks, copied_masks, stated_over
        from provisa.security.masking import (
            MaskingValidationError,
            resolve,
            rule_of,
            validate_masking_rule,
        )

        data_type = column["data_type"]
        given = [m for s in sorted(sources) if (m := self._masks(s)) is not None]
        of_sources = copied_masks(given, data_type, carried=carried, chain_of=self.chain_of)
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
        started = own if started == alone else _bare(started)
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
        """Each column of view ``table_id`` with the source columns it comes from, and whether it
        holds their values as they are."""
        if table_id not in self.found:
            self.found[table_id] = {}  # an entity's names may be read from a view over its own
            self.found[table_id] = await self._origins(table_id)
        return self.found[table_id]

    async def _fed(self, columns: frozenset[_Column]) -> _Origin:
        """``columns``, which an entity's build reads by name, with those each is read from where
        its table is a view read through; and whether each is held as it is."""
        out, carried = set(columns), True
        for column in columns:
            if column[0] not in self.through:
                continue
            for table_id, name in self.model.inputs(column) or {column}:
                carried = carried and name == column[1]
                if (origin := (await self.of(table_id)).get(name)) is not None:
                    out |= origin[0]
                    carried = carried and origin[1]
        return frozenset(out), carried

    async def _origins(self, table_id: int) -> dict[str, _Origin]:
        from provisa.mv.transform_view_rules import UNPLACED, _by_column, output_lineage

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
            conditions=True,
        )
        out: dict[str, _Origin] = {}
        for name, lineage in _by_column(list(self.model.columns[table_id]), relation).items():
            carried = self._carried(sql, name, frozenset())
            if UNPLACED in lineage:
                # Not placed: it may be of any column of any table a name in the definition may
                # mean. A name no registered table has gives nothing: there is no rule to copy.
                lineage, carried = (lineage - {UNPLACED}) | self._anything(sql, frozenset()), False
            found: set[_Column] = set()
            for source in lineage:
                more, unchanged = await self._of_entity(source)
                found |= {source} | more
                carried = carried and unchanged
            out[name] = (frozenset(found), carried)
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

    def _anything(
        self, sql: str, seen: frozenset[int], classes: frozenset[str] = frozenset()
    ) -> frozenset[_Column]:
        """Every column of every table a name in ``sql`` may mean."""
        from provisa.compiler.view_expand import parsed_view

        found: set[_Column] = set()
        for table in parsed_view(sql).find_all(exp.Table):
            if (said := _said(table)) in self.model.classes and said not in classes:
                found |= self._anything(self.model.classes[said], seen, classes | {said})
            for table_id in self.model.named(table) - seen:
                if table_id in self.through:
                    found |= self._anything(self.through[table_id], seen | {table_id}, classes)
                else:
                    found |= {(table_id, c) for c in self._published(table_id).values()}
        return frozenset(found)

    def _carried(self, sql: str, column: str, seen: frozenset[int]) -> bool:
        """Whether the definition ``sql`` gives its output ``column`` as a table's column is,
        through the views it reads and in each query a set operation joins."""
        from provisa.compiler.naming import apply_sql_name
        from provisa.core.column_lineage import unchanged

        branches = unchanged(sql)
        for outputs in branches:
            origin = outputs(column) or outputs(apply_sql_name(column))
            if origin is None:
                return False
            named = ".".join(p for p in (origin.db, origin.name) if p)
            if (body := self.model.classes.get(named.lower())) is not None:
                if not self._carried(body, origin.column or column, seen):
                    return False
                continue
            source = self.model.table_map.get(named)
            if source is None or source in seen:
                return False
            if source in self.through and not self._carried(
                self.through[source], origin.column or column, seen | {source}
            ):
                return False
        return bool(branches)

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
            sources, carried = await self._fed_view(golden_table(entity), name)
            # The column of the hub or values view it is read from, with what a steward set on it.
            on_hub = name in ("hub_key", "display_name")
            own = (read[HUB], name) if on_hub else (read[VALUES], "value")
            out[name] = (sources | {own}, carried)
        return out

    async def _of_entity(self, column: _Column) -> _Origin:
        """What ``column`` holds of the sources of an entity, where its table is an entity view;
        nothing, unchanged, where it is any other's."""
        from provisa.entities.served import view_of

        view = view_of(self.model.rows[column[0]])
        return (frozenset(), True) if view is None else await self._fed_view(view, column[1])

    async def _fed_view(self, view: "ServedTable", name: str) -> _Origin:
        """:meth:`_of_view`, through the views its sources are columns of."""
        sources, carried = await self._of_view(view, name)
        fed, unchanged = await self._fed(sources)
        return fed, carried and unchanged

    async def _of_view(self, view: "ServedTable", name: str) -> _Origin:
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
        alias lists, the texts it is found in, and any its builds read a name from before."""
        from provisa.entities.governance import entity_value_sources
        from provisa.entities.store import get_entity
        from provisa.entities.text.builtin import is_builtin
        from provisa.entities.text.scope import load_targets

        held = {"name": entity} if is_builtin(entity) else await get_entity(self.model.conn, entity)
        if held is None:
            return frozenset()  # declared before its entity is: nothing feeds it yet
        texts = [(t.table_id, t.column_name) for t in await load_targets(self.model.conn)]
        read = entity_value_sources(held, fed, self.model.rows, texts)
        others = _fed_by(s for s in fed if s["role"] not in _NAME_ROLES)
        named = _fed_by(s for s in fed if s["role"] in _NAME_ROLES)
        return named | (frozenset().union(*read.values()) - others)


def _fed_by(sources: Iterable[Mapping[str, Any]]) -> frozenset[_Column]:
    """The columns ``sources`` (``groundings.entity_sources`` rows) read: each its own and, for an
    attribute read through a lookup, the lookup's."""
    out: set[_Column] = set()
    for s in sources:
        out.add((s["table_id"], s["column_name"]))
        if s["lookup"] is not None:
            out.add((s["lookup"]["table_id"], s["lookup"]["column_name"]))
    return frozenset(out)
