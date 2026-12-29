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

A materialized view has its own rules and only those. The copy is made once, in the transaction
that makes the view, after its rows are written, and again for no column but one a later save adds.
It is a convenience to the view's owner, a starting point to edit: nothing done at a source
follows, and nothing is copied again or taken back when the definition changes.

A column so given its rules holds the record of it (``table_columns.rules_from``): the source
columns whose rules were copied, and what the configuration file that declares it, if one does,
states of it. A view with no record was made before a view had rules of its own, and is judged by
its sources until it is made again."""

# Requirements: REQ-1531, REQ-1922, REQ-2059, REQ-2163, REQ-2278, REQ-2281

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import select
from sqlglot import exp

from provisa.core.models import DERIVED_SOURCE_ID, MaskEntry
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
    from provisa.security.copied_masks import SourceMasks

#: A registered column: its table's id and its name.
_Column = tuple[int, str]
#: Where a view's column comes from: the source columns its value is computed from, and whether it
#: holds one's values as they are.
_Origin = tuple[frozenset[_Column], bool]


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

    def recorded(self, table_id: int) -> bool:
        """Whether view ``table_id`` was given rules of its own."""
        return any(h.record is not None for h in self.columns.get(table_id, {}).values())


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


def copied_from(record: Mapping[str, Any] | None, rules: str) -> list[str]:
    """The source columns whose ``rules`` ("masks", or "readers") a view's column started with, by
    its ``record``, each as schema.table.column."""
    return [] if record is None else [".".join(address[1:]) for address in record[rules]]


async def judged_by_their_own(conn: "Connection") -> set[int]:
    """The materialized views judged by their own rules alone: those made since a view was given
    its own."""
    stored = await stored_rules(conn)
    return {table_id for table_id in stored.ruled_alone if stored.recorded(table_id)}


async def copy_source_rules(
    conn: "Connection",
    before: Stored,
    *,
    only: int | None = None,
    declared: Iterable["Table"] | None = None,
) -> None:
    """Give each column of a materialized view a registration makes, and each it adds to one that
    has its own rules, its sources' masks and role restrictions. ``before``: :func:`stored_rules`
    as the registration began. ``only``: the one table registered. ``declared``: those of a
    configuration loaded, which makes each view it declares that has no rules of its own yet, and
    of one that has them changes what its file states otherwise than it did before."""
    from provisa.core.repositories import table as table_repo
    from provisa.entities.reading import one_reading

    now = await stored_rules(conn)
    if declared is not None:
        saved = await _registered(conn, declared) & now.columns.keys()
    elif only is not None:
        saved = {only} & now.columns.keys()
    else:
        raise ValueError("copy_source_rules is given a table registered, or those declared")
    due: dict[int, dict[str, dict | None]] = {}
    for table_id in saved:
        columns, was = now.columns[table_id], before.columns.get(table_id, {})
        if table_id not in now.ruled_alone:
            if now.recorded(table_id):  # it starts anew, should it be materialized again
                await table_repo.update_column_values(
                    conn, table_id, list(columns), {"rules_from": None}
                )
            continue
        own = table_id in before.ruled_alone and before.recorded(table_id)
        if table_id in before.ruled_alone and not own and declared is None:
            continue  # made before a view had rules of its own: an ordinary save changes nothing
        for name, held in columns.items():
            stated = None
            if declared is not None:
                stated = {"masks": _bare(held.masks), "readers": held.readers}
            record = was[name].record if own and name in was else None
            # A mask is of its column's type: one a file gives another type starts with one of that.
            retyped = record and was[name].masks and was[name].data_type != held.data_type
            if record is None or (stated is not None and (record["stated"] is None or retyped)):
                due.setdefault(table_id, {})[name] = stated
            elif stated is not None:
                # What the file states as it did before stays as its owner made it since.
                kept: dict[str, Any] = {}
                if stated["masks"] == record["stated"]["masks"]:
                    kept["masks"] = was[name].masks
                if stated["readers"] == record["stated"]["readers"]:
                    kept["visible_to"] = was[name].readers
                if record["stated"] != stated:
                    kept["rules_from"] = {**record, "stated": stated}
                if kept:
                    await table_repo.update_column_values(conn, table_id, name, kept)
    if not due:
        return
    own_rules = {t for t in now.ruled_alone if t in due or now.recorded(t)}
    copier = await _Copier.of(conn, due, own_rules)
    with one_reading(conn):  # every column of an entity's asks what feeds it
        for table_id in due:
            await copier.settle(table_id)


async def _registered(conn: "Connection", declared: Iterable["Table"]) -> set[int]:
    """The ids of the tables a configuration declares."""
    stated = {(t.source_id, t.schema_name, t.table_name) for t in declared}
    t = registered_tables.c
    found = await conn.execute_core(select(t.id, t.source_id, t.schema_name, t.table_name))
    return {r.id for r in found.fetchall() if (r.source_id, r.schema_name, r.table_name) in stated}


def _bare(masks: Iterable[Any]) -> list[dict]:
    """A mask list as a save stores it, without why each entry is what it is."""
    from provisa.security.sensitive import mask_entry_dict

    whole = (mask_entry_dict(MaskEntry.model_validate(entry)) for entry in masks)
    return [{k: v for k, v in entry.items() if k != "why"} for entry in whole]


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
    those of every table a name may mean. A name no registered table has gives none."""
    found = await conn.execute_core(
        select(registered_tables).where(registered_tables.c.retired.is_(False))
    )
    rows = {r.id: dict(r._mapping) for r in found.fetchall()}
    table_map, may_name = _names(rows.values())
    out: set[str] = set()
    for name in names:
        meant = {table_map[name]} if name in table_map else may_name.get(name.lower(), set())
        out |= {rows[t]["domain_id"] for t in meant}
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


async def _classes(conn: "Connection", texts: Iterable[str]) -> dict[str, str]:
    """The body of each ontology Class (REQ-2163), by the name it is read by, where one of
    ``texts`` may name one."""
    from provisa.api._ontology_classes import read_class_tables
    from provisa.compiler.ontology_classes import class_view_key, whole_body
    from provisa.core.repositories import table as table_repo
    from provisa.security.rights import ONTOLOGY_DOMAIN_ID

    if not any(ONTOLOGY_DOMAIN_ID in text.lower() for text in texts):
        return {}
    classes, _refused = await read_class_tables(conn, await table_repo.list_all(conn))
    return {class_view_key(row).lower(): whole_body(row) for row in classes}


@dataclass
class _Copier:
    """The model as registered, and the columns due (:func:`copy_source_rules`)."""

    conn: "Connection"
    #: The columns due of each view, with what a configuration file states of each.
    due: Mapping[int, Mapping[str, dict | None]]
    rows: dict[int, dict]
    columns: dict[int, dict[str, dict]]
    table_map: dict[str, int]
    transforms: dict[str, dict]
    commands: dict[str, dict]
    ruled: Mapping[Any, tuple]
    #: The roles as the model's build expands them, and each one's chain.
    roles: dict[str, dict]
    chains: dict[str, list[str]]
    #: The definitions read through, by the name each is read by: a Class's, and that of a view
    #: with no rules of its own.
    views: dict[str, str]
    settled: set[int] = field(default_factory=set)

    @classmethod
    async def of(
        cls, conn: "Connection", due: Mapping[int, Mapping[str, dict | None]], own: set[int]
    ) -> "_Copier":
        """``own``: the views with rules of their own, those due among them."""
        from provisa.compiler.view_expand import view_key
        from provisa.core.repositories import column_rule
        from provisa.entities.served import is_entity_view
        from provisa.reference_library.domain_tables import owned_kind
        from provisa.security.column_rules import with_computed_rules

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
        views = {
            view_key(row["schema_name"], row["table_name"]): defined_sql(row)
            for table_id, row in rows.items()
            if row["source_id"] == DERIVED_SOURCE_ID
            and row["view_sql"] is not None
            and table_id not in own
            and not (is_entity_view(row) or owned_kind(row) is not None)
        }
        texts = [*views.values(), *(defined_sql(rows[t]) for t in due)]
        return cls(
            conn,
            due,
            rows,
            columns,
            _names(rows.values())[0],
            *await _applied(conn),
            with_computed_rules(await column_rule.ruled_columns(conn), rows.values()),
            *await _roles(conn),
            views | await _classes(conn, texts),
        )

    def chain_of(self, role_id: str) -> list[str]:
        """A role with its ancestors; a list may name a role since deleted, which has none."""
        return self.chains.get(role_id, [role_id])

    async def settle(self, table_id: int) -> None:
        """Store what the columns due of view ``table_id`` start with, once, after those of the
        views it reads."""
        from provisa.core.repositories import table as table_repo
        from provisa.security.copied_masks import hidden_roles_removed

        if table_id in self.settled or table_id not in self.due:
            return
        self.settled.add(table_id)
        origins = await self._origins(table_id)
        for name, stated in self.due[table_id].items():
            column = self.columns[table_id][name]
            sources, carried = origins[name]
            for source in sorted({source for source, _name in sources}):
                await self.settle(source)
            given = {s: m for s in sorted(sources) if (m := self._masks(s)) is not None}
            masks, hidden = self._started(column, list(given.values()), carried)
            readers = hidden_roles_removed(
                column["visible_to"],
                hidden.union(*(self._hidden(s) for s in sources)),
                self.chains,
            )
            masking = [s for s in given if given[s].masks]
            hiding = [s for s in sorted(sources) if self._hidden(s) or (hidden and s in masking)]
            masked, narrowed = masks != _bare(column["masks"]), readers != column["visible_to"]
            values = {
                "masks": await self._stamped(table_id, column, masks),
                "visible_to": readers,
                "rules_from": {
                    "masks": [self._address(s) for s in masking] if masked else [],
                    "readers": [self._address(s) for s in hiding] if narrowed else [],
                    "stated": stated,
                },
            }
            column.update(values)
            await table_repo.update_column_values(self.conn, table_id, name, values)

    def _address(self, column: _Column) -> list[str]:
        """What ``column`` is named by in every environment of the org."""
        row = self.rows[column[0]]
        return [row["source_id"], row["schema_name"], row["table_name"], column[1]]

    def _started(
        self, column: dict, given: list["SourceMasks"], carried: bool
    ) -> tuple[list[dict], frozenset[str]]:
        """The mask list ``column`` starts with, a mask its registration states standing over its
        sources'; and the roles it is hidden from instead: those a key that cannot be masked as
        NULL would be completely masked for."""
        from provisa.security.copied_masks import SourceMasks, copied_masks, stated_over
        from provisa.security.masking import (
            MaskingValidationError,
            resolve,
            rule_of,
            validate_masking_rule,
        )

        data_type, own = column["data_type"], _bare(column["masks"])
        stated = SourceMasks(tuple(own), data_type)
        of_sources = copied_masks(given, data_type, carried=carried, chain_of=self.chain_of)
        started = stated_over(stated, of_sources, chain_of=self.chain_of)
        alone = copied_masks([stated], data_type, carried=True, chain_of=self.chain_of)
        started = own if started == alone else _bare(started)
        if column["is_primary_key"]:
            try:
                for entry in started:
                    if entry["mask"] is not None:
                        validate_masking_rule(rule_of(entry["mask"]), "", data_type, False)
            except MaskingValidationError:
                masked = {
                    r for r, chain in self.chains.items() if resolve(started, chain, data_type)
                }
                return [], frozenset(masked)
        return started, frozenset()

    async def _stamped(self, table_id: int, column: dict, masks: list[dict]) -> list[dict]:
        """``masks`` as a save stores them, each entry with its why (REQ-2094): the registration's
        own where it stated the entry, else stamped as this change's."""
        from provisa.judgments.evidence import evidence
        from provisa.judgments.why import stamp_for

        name = column["column_name"]
        row = self.rows[table_id]
        address = {k: row[k] for k in ("source_id", "schema_name", "table_name")}
        out: list[dict] = []
        for i, entry in enumerate(masks):
            known = next((m for m in column["masks"] if _bare([m]) == [entry]), None)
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
        of_table = expanded(
            row["table_name"], row["computed_columns"], list(self.columns[table_id])
        )
        for computed, expression in of_table:
            if computed == name:
                return frozenset((table_id, c.name) for c in expression.find_all(exp.Column))
        return None

    def _masks(self, column: _Column) -> "SourceMasks | None":
        """The masks ``column`` is read through; None for one its table does not register."""
        from provisa.security.column_rules import floor_entries
        from provisa.security.copied_masks import SourceMasks, copied_masks

        table_id, name = column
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
        """The roles ``column`` is hidden from: served another column of its table, or reaching
        its domain, and not served this one; or named, itself or an ancestor, by a hide rule. One
        its table's domain alone keeps from it is none of them."""
        from provisa.security.column_rules import HIDE
        from provisa.security.inheritance import holds_entry
        from provisa.security.rights import reaches_domain, reads_data, served_roles

        table_id, name = column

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
            domain = self.rows[table_id]["domain_id"]
            reaching = {
                r
                for r, role in self.roles.items()
                if reads_data(role["capabilities"])
                and reaches_domain(role["domain_access"], domain)
            }
            hidden |= reaching - served_roles(self.roles, self.chains, domain, held)
        else:
            hidden |= frozenset().union(*(self._hidden(i) for i in self._inputs(column) or ()))
        return frozenset(hidden)

    # --- where a view's column comes from ---

    async def _origins(self, table_id: int) -> dict[str, _Origin]:
        """Each column of view ``table_id`` with where it comes from."""
        from provisa.mv.transform_view_rules import COMPUTED, UNPLACED, _by_column, output_lineage

        golden = await self._golden_origins(table_id)
        if golden is not None:
            return golden
        relation = output_lineage(
            defined_sql(self.rows[table_id]),
            self.table_map,
            self._published,
            self._read_as,
            self.views,
            self.transforms,
            self.commands,
            marked=True,
        )
        out: dict[str, _Origin] = {}
        for name, lineage in _by_column(list(self.columns[table_id]), relation).items():
            sources = lineage - {COMPUTED, UNPLACED}
            carried = sources == lineage
            for source in sources:
                more, unchanged = await self._of_entity(source)
                sources, carried = sources | more, carried and unchanged
            out[name] = (sources, carried)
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

    # --- entities ---

    async def _golden_origins(self, table_id: int) -> dict[str, _Origin] | None:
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
        out: dict[str, _Origin] = {}
        for name in names:
            sources, carried = await self._of_view(golden_table(entity), name)
            # The column of the hub or values view it is read from, with what a steward set on it.
            on_hub = name in ("hub_key", "display_name")
            own = (read[HUB], name) if on_hub else (read[VALUES], "value")
            out[name] = (sources | {own}, carried)
        return out

    async def _of_entity(self, column: _Column) -> _Origin:
        """What ``column`` holds of the sources of an entity, where its table is an entity view;
        nothing, unchanged, where it is any other's."""
        from provisa.entities.served import view_of

        view = view_of(self.rows[column[0]])
        return (frozenset(), True) if view is None else await self._of_view(view, column[1])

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
        alias lists, the texts it may be found in, and any its builds read a name from before."""
        from provisa.entities.governance import entity_value_sources
        from provisa.entities.store import get_entity
        from provisa.entities.text.scope import load_targets

        read = {(t.table_id, t.column_name) for t in await load_targets(self.conn)}
        # None: declared before its entity is, or of a type no text has been found to name yet.
        if (held := await get_entity(self.conn, entity)) is not None:
            read = read.union(*entity_value_sources(held, fed, self.rows).values())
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
