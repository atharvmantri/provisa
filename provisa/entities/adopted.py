# Copyright (c) 2026 Kenneth Stott
# Canary: 8ca01ac7-606d-4fd7-8150-53d0a088fe35
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2281, AN ADOPTED VIEW FOLLOWS ITS ENTITY: the materialized views domains adopted an entity's
golden records as, each written again from the entity.

The SQL of an adopted view is the entity's golden record's, whole: no one edits it. The columns it
registers are the adopter's choice of them, so what they left out stays out and what they named,
masked or granted stays so. A column is new to the view when the entity did not offer it at the last
sync, which the view's ``golden_record`` records (``GoldenRecord.columns``)."""

# Requirements: REQ-2281

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import sqlglot
from sqlalchemy import select
from sqlglot import exp

if TYPE_CHECKING:
    from provisa.core.database import Connection
    from provisa.core.repositories.integrity import Dependent
    from provisa.entities.views import Declared

log = logging.getLogger(__name__)


def _with_kept(sql: str, kept: Iterable[str]) -> str:
    """``sql`` with each column of ``kept``, which the entity gives no value of, as NULL."""
    names = list(kept)
    if not names:
        return sql
    # REQ-913: writer -- the definition's own SQL, as the declaration rendered it.
    tree = sqlglot.parse_one(sql, read="postgres")
    assert isinstance(tree, exp.Select)
    empty = [exp.alias_(exp.cast(exp.null(), "text"), name, quoted=True) for name in names]
    return tree.select(*empty).sql(dialect="postgres")


async def column_users(
    conn: "Connection", table_id: int, column: str
) -> "tuple[list[Dependent], list[str]]":
    """What uses ``column`` of the view, as a save dropping it is refused for: the objects that
    refer to it, and the view's own computed columns that read it."""
    from provisa.compiler.computed_expand import inputs
    from provisa.core.repositories.computed_column import computed_reads
    from provisa.core.repositories.integrity import column_dependents

    reads = await computed_reads(conn, {table_id})
    return (
        await column_dependents(conn, table_id, column),
        [name for (_, name), read in reads.items() if column in inputs(read.expression)],
    )


async def kept_columns(conn: "Connection", table_id: int) -> list[str]:
    """The columns of the adopted view its entity no longer has, kept empty for what uses them."""
    from provisa.core.repositories import table as table_repo

    stored = await table_repo.get(conn, table_id)
    assert stored is not None  # listed by the caller in this transaction
    offered = stored["golden_record"].get("columns")
    if offered is None:
        return []  # not written from its entity yet: nothing has been kept
    return [c["column_name"] for c in stored["columns"] if c["column_name"] not in offered]


async def follow(conn: "Connection", golden: Mapping[str, "Declared"]) -> bool:
    """Bring each adopted view to its entity's golden record: ``golden``, by entity. A view whose
    entity declares none (out of service, or two of its values taking one name, which is reported
    where it is declared) is left as it is. True when a view changed."""
    from provisa.core.schema_org import registered_tables as rt

    rows = (
        await conn.execute_core(
            select(rt.c.id, rt.c.golden_record)
            .where(rt.c.golden_record.is_not(None), rt.c.retired.is_(False))
            .order_by(rt.c.id)
        )
    ).fetchall()
    changed = False
    for row in rows:
        declared = golden.get(row.golden_record["entity"])
        if declared is not None:
            changed = await _follow(conn, row.id, declared) or changed
    return changed


async def _follow(conn: "Connection", table_id: int, declared: "Declared") -> bool:
    from provisa.core.models import Column, GoldenRecord, Table
    from provisa.core.repositories import table as table_repo

    stored = await table_repo.get(conn, table_id)
    assert stored is not None  # read in this transaction
    marker = GoldenRecord.model_validate(stored["golden_record"])
    held = {c["column_name"]: c for c in stored["columns"]}
    offered = [name for name, _type in declared.view.columns]
    # A marker that records none is a view adopted before they were: which of the columns it lacks
    # its adopter left out is not known, so it is given none of them.
    known = set(offered if marker.columns is None else marker.columns)

    said: list[tuple] = []  # told once, when the view is written, not by every model build after it
    named = {(c["alias"] or name): name for name, c in held.items()}
    gained = []
    for name in offered:
        if name in held or name in known:
            continue
        if name in named:
            said.append(
                (
                    "adopted view %r is given no column %r of entity %r: its column %r has "
                    "that name",
                    stored["table_name"],
                    name,
                    marker.entity,
                    named[name],
                )
            )
            continue
        gained.append(name)

    kept = []
    for name in (n for n in held if n not in offered):
        dependents, computed = await column_users(conn, table_id, name)
        if dependents or computed:
            kept.append(name)
            said.append(
                (
                    "adopted view %r keeps column %r, which entity %r no longer has, empty: "
                    "used by %s",
                    stored["table_name"],
                    name,
                    marker.entity,
                    ", ".join([f"{d.ref.kind} {d.label}" for d in dependents] + computed),
                )
            )

    sql = _with_kept(declared.sql, kept)
    # One refused its name is not recorded: it is still new when the name is free.
    recorded = [n for n in offered if n in held or n in known or n in gained]
    columns = [n for n in held if n in offered or n in kept] + gained
    if sql == stored["view_sql"] and recorded == marker.columns and columns == list(held):
        return False
    for message in said:
        log.warning(*message)
    stated = Table(
        source_id=stored["source_id"],
        domain_id=stored["domain_id"],
        schema_name=stored["schema_name"],
        table_name=stored["table_name"],
        view_sql=sql,
        materialize=True,
        golden_record=marker.model_copy(update={"columns": recorded}),
        columns=[
            Column(name=n, data_type=held[n]["data_type"], visible_to=held[n]["visible_to"] or [])
            if n in held
            else Column(name=n, data_type="varchar", visible_to=[])
            for n in columns
        ],
    )
    await table_repo.upsert(conn, await table_repo.keep_unstated(conn, stated))
    return True
