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

Run in the transaction that registers the view, after its rows are written: over the columns the
registration added when an administrator saves it, and over those it added or changed when a
configuration is loaded. From then on they are the owner's to change, and nothing done at a source
follows."""

# Requirements: REQ-1922, REQ-2059, REQ-2278, REQ-2281

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlglot import exp

from provisa.core.models import DERIVED_SOURCE_ID
from provisa.core.schema_org import registered_tables, table_columns, tracked_functions

if TYPE_CHECKING:
    from provisa.core.database import Connection
    from provisa.entities.served import ServedTable

#: A registered column: its table's id and its name.
_Column = tuple[int, str]
#: Each materialized view's stored columns, each with its mask list and its readers.
Stored = dict[int, dict[str, tuple[list[dict], list[str]]]]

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
    """The columns of every materialized view in service, as stored now: what
    :func:`copy_source_rules` tells a registration's own columns from."""
    out: Stored = {}
    rows = await conn.execute_core(
        select(
            table_columns.c.table_id,
            table_columns.c.column_name,
            table_columns.c.masks,
            table_columns.c.visible_to,
        )
        .join(registered_tables, registered_tables.c.id == table_columns.c.table_id)
        .where(
            registered_tables.c.source_id == DERIVED_SOURCE_ID,
            registered_tables.c.view_sql.is_not(None),
            registered_tables.c.materialize.is_(True),
            registered_tables.c.retired.is_(False),
        )
    )
    for r in rows.fetchall():
        out.setdefault(r.table_id, {})[r.column_name] = (r.masks, r.visible_to)
    return out


async def copy_source_rules(
    conn: "Connection", before: Stored, *, only: int | None = None, declared: bool = False
) -> None:
    """Give each column a registration added to a materialized view its sources' masks and role
    restrictions. ``before``: :func:`stored_rules` as the registration began. ``only``: the one
    view registered. ``declared``: a configuration was loaded, which writes a view's columns as
    its file states them: one whose masks (or readers) it changed starts again from the sources',
    beside what the file states."""
    now = await stored_rules(conn)
    due: dict[int, dict[str, tuple[bool, bool]]] = {}
    for table_id, columns in now.items():
        if only is not None and table_id != only:
            continue
        held = before.get(table_id, {})
        for name, (masks, readers) in columns.items():
            if name not in held:
                due.setdefault(table_id, {})[name] = (True, True)
            elif declared:
                was_masks, was_readers = held[name]
                changed = (_bare(masks) != _bare(was_masks), readers != was_readers)
                if any(changed):
                    due.setdefault(table_id, {})[name] = changed
    if due:
        from provisa.entities.reading import one_reading

        copier = await _Copier.read(conn, due, before)
        with one_reading(conn):  # every column of an entity's asks what feeds it
            for table_id in due.keys() - copier.through.keys():
                copier.origins[table_id] = await copier._origins(table_id)
        for table_id in due:
            await copier.settle(table_id)


def _bare(masks: Iterable[dict]) -> list[dict]:
    """A mask list without why each entry is what it is."""
    return [{k: v for k, v in e.items() if k != "why"} for e in masks]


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
    return {name: next(iter(ids)) for name, ids in chosen.items() if len(ids) == 1}, every


@dataclass
class _Copier:
    """The model as registered, and the columns due (:func:`copy_source_rules`)."""

    conn: "Connection"
    due: dict[int, dict[str, tuple[bool, bool]]]
    #: The views' columns as the registration began (:func:`stored_rules`).
    before: Stored
    rows: dict[int, dict]
    columns: dict[int, dict[str, dict]]
    table_map: dict[str, int]
    may_name: dict[str, set[int]]
    transforms: dict[str, dict]
    commands: dict[str, dict]
    ruled: Mapping[Any, tuple]
    chains: dict[str, list[str]]
    #: The definitions read through: a view with no rules of its own, by its id.
    through: dict[int, str] = field(default_factory=dict)
    #: Where the columns of each view due come from (:meth:`_origins`).
    origins: dict[int, dict[str, tuple[frozenset[_Column], bool]]] = field(default_factory=dict)
    settled: set[int] = field(default_factory=set)

    @classmethod
    async def read(
        cls, conn: "Connection", due: dict[int, dict[str, tuple[bool, bool]]], before: Stored
    ) -> "_Copier":
        from provisa.core.repositories import column_rule, role
        from provisa.entities.served import is_entity_view
        from provisa.reference_library.domain_tables import owned_kind
        from provisa.security.column_rules import with_computed_rules
        from provisa.security.inheritance import role_chains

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
        copier = cls(
            conn,
            due,
            before,
            rows,
            columns,
            table_map,
            may_name,
            transforms,
            commands,
            with_computed_rules(await column_rule.ruled_columns(conn), rows.values()),
            role_chains(await role.list_all(conn)),
        )
        for table_id, row in rows.items():
            if row["source_id"] != DERIVED_SOURCE_ID or row["view_sql"] is None:
                continue
            if is_entity_view(row) or owned_kind(row) is not None:
                continue
            if not row["materialize"] or stored_alone(row, transforms, commands):
                copier.through[table_id] = defined_sql(row)
        return copier

    def chain_of(self, role_id: str) -> list[str]:
        """A role with its ancestors; a list may name a role since deleted, which has none."""
        return self.chains.get(role_id, [role_id])

    async def settle(self, table_id: int) -> None:
        """Store what the columns due of view ``table_id`` start with, once."""
        from provisa.core.repositories import table as table_repo
        from provisa.security.copied_masks import (
            SourceMasks,
            copied_masks,
            hidden_roles_removed,
        )

        if table_id in self.settled:
            return
        self.settled.add(table_id)
        if table_id not in self.due or table_id in self.through:
            return  # read through its inputs' own rules, which are not copied
        origins = self.origins[table_id]
        for name, (masks_due, readers_due) in self.due[table_id].items():
            column = self.columns[table_id][name]
            sources, carried = origins[name]
            for source in sorted({source for source, _name in sources}):
                await self.settle(source)
            values: dict[str, Any] = {}
            if masks_due:
                own = SourceMasks(tuple(_bare(column["masks"])), column["data_type"])
                given = [m for s in sorted(sources) if (m := self._masks(s)) is not None]
                of_sources = copied_masks(
                    given, column["data_type"], carried=carried, chain_of=self.chain_of
                )
                # What the registration states itself is kept where it is as strict.
                started = copied_masks(
                    [own, SourceMasks(tuple(of_sources), column["data_type"])],
                    column["data_type"],
                    carried=True,
                    chain_of=self.chain_of,
                )
                alone = copied_masks(
                    [own], column["data_type"], carried=True, chain_of=self.chain_of
                )
                if started != alone:
                    values["masks"] = await self._stamped(table_id, column, started)
            if readers_due:
                hidden = frozenset().union(*(self._hidden(s) for s in sources))
                readers = hidden_roles_removed(column["visible_to"], hidden, self.chains)
                if readers != column["visible_to"]:
                    values["visible_to"] = readers
            if values:
                column.update(values)
                await table_repo.update_column_values(self.conn, table_id, name, values)

    async def _stamped(self, table_id: int, column: dict, masks: list[dict]) -> list[dict]:
        """``masks`` as a save stores them, each entry with its why (REQ-2094): the registration's
        own where it stated the entry, the one the column held where it held the entry already (a
        configuration loaded again decides nothing anew), else stamped as this change's."""
        from provisa.judgments.evidence import evidence
        from provisa.judgments.why import stamp_for

        name = column["column_name"]
        row = self.rows[table_id]
        held, _readers = self.before.get(table_id, {}).get(name, ([], []))
        address = {k: row[k] for k in ("source_id", "schema_name", "table_name")}
        out: list[dict] = []
        for i, entry in enumerate(masks):
            known = next((m for m in [*column["masks"], *held] if _bare([m]) == [entry]), None)
            out.append(
                known
                or {
                    **entry,
                    "why": await stamp_for(
                        self.conn,
                        None,
                        None,
                        changed=True,
                        where=f"{row['table_name']}.{name} mask entry {i + 1}",
                        evidence=lambda: evidence(self.conn, None, address, name),
                    ),
                }
            )
        return out

    # --- a source column's own rules ---

    def _inputs(self, column: _Column) -> frozenset[_Column] | None:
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

    def _masks(self, column: _Column) -> Any:
        """The masks ``column`` is read through; None for one no longer registered, whose rules
        went with it."""
        from provisa.security.column_rules import floor_entries
        from provisa.security.copied_masks import SourceMasks, copied_masks

        table_id, name = column
        if table_id not in self.rows:
            return None
        rules = self.ruled.get(("column", table_id, name), ())
        held = self.columns[table_id].get(name)
        if held is not None:
            return SourceMasks((*_bare(held["masks"]), *floor_entries(rules)), held["data_type"])
        inputs = self._inputs(column)
        if inputs is None:
            return None
        of = [m for i in sorted(inputs) if (m := self._masks(i)) is not None]
        # Every mask on it is a complete one, whatever its type: written as text's.
        masks = copied_masks(of, "varchar", carried=False, chain_of=self.chain_of)
        return SourceMasks((*masks, *floor_entries(rules)), "varchar")

    def _hidden(self, column: _Column) -> frozenset[str]:
        """The roles ``column`` is hidden from: served another column of its table and not this
        one, or named, itself or an ancestor, by a hide rule."""
        from provisa.security.column_rules import HIDE
        from provisa.security.inheritance import holds_entry

        table_id, name = column
        if table_id not in self.rows:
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
        held = self.columns[table_id].get(name)
        if held is not None:
            hidden |= readers(self.columns[table_id].values()) - readers([held])
        else:
            hidden |= frozenset().union(*(self._hidden(i) for i in self._inputs(column) or ()))
        return frozenset(hidden)

    # --- where a view's column comes from ---

    async def _origins(self, table_id: int) -> dict[str, tuple[frozenset[_Column], bool]]:
        """Each column of view ``table_id`` with the source columns it comes from, and whether it
        holds their values as they are."""
        from provisa.mv.transform_view_rules import UNPLACED, _by_column, output_lineage

        golden = await self._golden_origins(table_id)
        if golden is not None:
            return golden
        sql = defined_sql(self.rows[table_id])
        from provisa.compiler.view_expand import view_key

        views = {
            view_key(self.rows[t]["schema_name"], self.rows[t]["table_name"]): through
            for t, through in self.through.items()
        }
        relation = output_lineage(
            sql,
            self.table_map,
            self._published,
            self._read_as,
            views,
            self.transforms,
            self.commands,
        )
        out: dict[str, tuple[frozenset[_Column], bool]] = {}
        for name, lineage in _by_column(list(self.columns[table_id]), relation).items():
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
        origins: Mapping[str, tuple[frozenset[_Column], bool]],
    ) -> dict[str, tuple[frozenset[_Column], bool]]:
        """The origins of the times a bitemporal view answers beside what its definition gives
        (REQ-2064), registered with it: each is read from the view's own valid or recorded time."""
        from provisa.mv.bitemporal import READ_COLUMNS, RECORDED_AT

        row = self.rows[table_id]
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
            c["alias"] or apply_sql_name(name): name for name, c in self.columns[table_id].items()
        }
        computed = self.rows[table_id]["computed_columns"]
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

    def _named(self, table: exp.Table) -> set[int]:
        parts = [p for p in (table.catalog, table.db, table.name) if p]
        said = ".".join(parts).lower()
        return {i for name, ids in self.may_name.items() if name.lower() == said for i in ids}

    def _anything(self, sql: str, seen: frozenset[int]) -> frozenset[_Column]:
        """Every column of every table a name in ``sql`` may mean."""
        from provisa.compiler.view_expand import parsed_view

        found: set[_Column] = set()
        for table in parsed_view(sql).find_all(exp.Table):
            for table_id in self._named(table) - seen:
                if table_id in self.through:
                    found |= self._anything(self.through[table_id], seen | {table_id})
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
            source = self.table_map.get(".".join(p for p in (origin.db, origin.name) if p))
            if source is None or source in seen:
                return False
            if source in self.through and not self._carried(
                self.through[source], origin.column or column, seen | {source}
            ):
                return False
        return bool(branches)

    # --- entities ---

    async def _golden_origins(
        self, table_id: int
    ) -> dict[str, tuple[frozenset[_Column], bool]] | None:
        """The origins of an adopted golden record's columns (REQ-2281), each a value of its
        entity: its definition folds the values table, which holds every value of it in one
        column. None for any other view, and for one whose definition is no longer the record's."""
        from provisa.compiler.view_expand import parsed_view
        from provisa.entities import golden
        from provisa.entities.groundings import entity_sources
        from provisa.entities.served import HUB, VALUES, golden_table, view_of

        row = self.rows[table_id]
        if row["golden_record"] is None:
            return None
        entity = row["golden_record"]["entity"]
        names = self.columns[table_id]
        record = [
            c
            for c in golden.record_columns(entity, await entity_sources(self.conn, entity))
            if c.name in names
        ]
        if parsed_view(golden.record_sql(entity, record)) != parsed_view(defined_sql(row)):
            return None
        read = {
            view.kind: t
            for t, r in self.rows.items()
            if (view := view_of(r)) is not None and view.key == entity
        }
        out: dict[str, tuple[frozenset[_Column], bool]] = {}
        for name in names:
            sources, carried = await self._of_view(golden_table(entity), name)
            # The column of the hub or values view it is read from, with what a steward set on it.
            on_hub = name in ("hub_key", "display_name")
            own = (read[HUB], name) if on_hub else (read[VALUES], "value")
            out[name] = (sources | {own}, carried)
        return out

    async def _of_entity(self, column: _Column) -> tuple[frozenset[_Column], bool]:
        """What ``column`` holds of the sources of an entity, where its table is an entity view;
        nothing, unchanged, where it is any other's."""
        from provisa.entities.served import view_of

        view = view_of(self.rows[column[0]])
        return (frozenset(), True) if view is None else await self._of_view(view, column[1])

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
            fed = [s for s in await entity_sources(self.conn) if s["domain_id"] == view.key]
            texts = {
                (t.table_id, t.column_name)
                for t in await load_targets(self.conn)
                if t.domain_id == view.key
            }
            keys = {(s["table_id"], k) for s in fed for k in s["key_columns"]}
            return _fed_by(fed) | keys | texts, False
        fed = await entity_sources(self.conn, view.key)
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

        held = {"name": entity} if is_builtin(entity) else await get_entity(self.conn, entity)
        if held is None:
            return frozenset()  # declared before its entity is: nothing feeds it yet
        texts = [(t.table_id, t.column_name) for t in await load_targets(self.conn)]
        read = entity_value_sources(held, fed, self.rows, texts)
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
