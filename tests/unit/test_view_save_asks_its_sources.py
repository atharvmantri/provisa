# Copyright (c) 2026 Kenneth Stott
# Canary: e70b1d5c-94f2-4a68-8c3e-25d6a9f70b14
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Saving a view over again asks of its definition what registering it does: that whoever saves it
reaches the domain of each table it reads (REQ-1531), and that its columns have the rules of the
source columns they are read from (REQ-1922)."""

# Requirements: REQ-1531, REQ-1922

from __future__ import annotations

import types

import pytest
from sqlalchemy import insert, select, update

import provisa.api.app as appmod
from provisa.api.admin import domain_guard, schema_mutation, schema_mutation_ops
from provisa.api.admin.types import ColumnInput
from provisa.core.models import DERIVED_SOURCE_ID
from provisa.core.schema_org import domains, registered_tables, table_columns
from tests.unit.table_version import as_read
from tests.unit.test_table_save_atomic import _input, _served, plane  # noqa: F401

pytestmark = pytest.mark.unit

GONE = [{"to": ["support"], "mask": {"type": "constant", "value": "gone"}}, {"mask": None}]
AUTHOR = [
    "table_registration", "create_view", "query_development", "view_governance", "column_grant",
]  # fmt: skip


@pytest.fixture
async def author(plane, monkeypatch):  # noqa: F811
    """One who edits tables and authors views in sales alone, and changes no mask."""
    role = {
        "id": "support",
        "capabilities": AUTHOR,
        "domain_access": ["sales"],
        "own_domain_access": ["sales"],
    }
    monkeypatch.setattr(appmod.state, "roles", {"support": role}, raising=False)
    async with plane.acquire() as conn:
        await conn.execute_core(insert(domains).values(id="hr"))

    def info(identity):
        held = types.SimpleNamespace(identity=identity, active_org_id="a", role="support")
        return types.SimpleNamespace(context={"request": types.SimpleNamespace(state=held)})

    def _named(*names: str) -> list[ColumnInput]:
        return [ColumnInput(name=n, data_type="varchar", visible_to=["support"]) for n in names]

    staff = {"table_name": "staff", "domain_id": "hr", "columns": _named("id", "ssn")}
    for extra in ({}, staff):
        done = await schema_mutation_ops.register_table(info(None), _input(**extra))
        assert done.success, done.message
    async with plane.acquire() as conn:
        for table, column in (("staff", "ssn"), ("orders", "status")):
            await conn.execute_core(
                update(table_columns)
                .where(
                    table_columns.c.table_id
                    == select(registered_tables.c.id)
                    .where(registered_tables.c.table_name == table)
                    .scalar_subquery(),
                    table_columns.c.column_name == column,
                )
                .values(masks=GONE)
            )
    identity = types.SimpleNamespace(user_id="u", roles=["support"], acting_roles=["support"])
    return plane, info(identity)


def _view(sql: str):
    return _input(
        source_id=DERIVED_SOURCE_ID,
        schema_name="views",
        table_name="standing",
        view_sql=sql,
        materialize=True,
        columns=[ColumnInput(name="x", data_type="varchar", visible_to=["support"])],
    )


async def _held(db) -> tuple[str, list]:
    async with db.acquire() as conn:
        row = (
            await conn.execute_core(
                select(registered_tables.c.view_sql, table_columns.c.masks)
                .join(table_columns, table_columns.c.table_id == registered_tables.c.id)
                .where(registered_tables.c.table_name == "standing")
            )
        ).one()
    return row.view_sql, row.masks


ORDERS = "SELECT id AS x FROM sales.orders"


async def _registered(author) -> None:
    made = await schema_mutation_ops.register_table(author[1], _view(ORDERS))
    assert made.success, made.message


@pytest.mark.parametrize(
    "name", ["hr.staff", "staff", "public.staff", "hr.staff(as_of => '2026-01-15')"]
)
async def test_saving_a_view_to_read_another_domain_is_refused(author, name):
    db, info = author
    await _registered(author)
    moved = await as_read(db, _view(f"SELECT ssn AS x FROM {name}"))
    with pytest.raises(PermissionError, match="hr"):
        await schema_mutation.Mutation().update_table(info, moved)
    assert await _held(db) == (ORDERS, [])


async def test_a_column_saved_to_read_another_source_column_has_its_masks(author):
    db, info = author
    await _registered(author)
    moved = await as_read(db, _view("SELECT status AS x FROM sales.orders"))
    done = await schema_mutation.Mutation().update_table(info, moved)
    assert done.success, done.message
    assert (await _held(db))[1][0]["mask"] == GONE[0]["mask"]


async def _record(db) -> dict | None:
    async with db.acquire() as conn:
        found = (
            select(table_columns.c.rules_from)
            .join(registered_tables, registered_tables.c.id == table_columns.c.table_id)
            .where(registered_tables.c.table_name == "standing")
        )
        return (await conn.execute_core(found)).scalar_one()


async def _made_before(author) -> None:
    """The view over the masked column, registered before a view's columns were given rules."""
    db, info = author
    made = await schema_mutation_ops.register_table(info, _view(MASKED))
    assert made.success, made.message
    async with db.acquire() as conn:
        await conn.execute_core(
            update(table_columns)
            .where(
                table_columns.c.table_id
                == select(registered_tables.c.id)
                .where(registered_tables.c.table_name == "standing")
                .scalar_subquery()
            )
            .values(masks=[], rules_from=None)
        )


MASKED = "SELECT status AS x FROM sales.orders"


async def test_an_ordinary_save_of_a_view_made_before_copies_nothing(author):
    db, info = author
    await _made_before(author)
    again = await as_read(db, _view(MASKED + " WHERE id IS NOT NULL"))
    done = await schema_mutation.Mutation().update_table(info, again)
    assert done.success, done.message
    assert (await _held(db))[1] == []
    assert await _record(db) is None


async def test_a_view_made_before_and_registered_again_is_given_its_sources_masks(author):
    from provisa.core import model_change
    from provisa.core.repositories import table as table_repo

    db, info = author
    await _made_before(author)
    async with db.acquire() as conn, model_change.scope("test"):
        found = select(registered_tables.c.id).where(registered_tables.c.table_name == "standing")
        assert await table_repo.delete(conn, (await conn.execute_core(found)).scalar_one())
    made = await schema_mutation_ops.register_table(info, _view(MASKED))
    assert made.success, made.message
    assert (await _held(db))[1][0]["mask"] == GONE[0]["mask"]
    record = await _record(db)
    assert record is not None and record["sources"] == [["pg", "public", "orders", "status"]]


async def test_registering_the_table_a_view_waits_for_gives_the_view_its_rules(author):
    db, info = author
    made = await schema_mutation_ops.register_table(info, _view("SELECT id AS x FROM sales.late"))
    assert made.success, made.message
    assert await _record(db) == {"awaits": ["sales.late"]}
    made = await schema_mutation_ops.register_table(info, _input(table_name="late"))
    assert made.success, made.message
    record = await _record(db)
    assert record is not None and record["awaits"] == []
    assert record["sources"] == [["pg", "public", "late", "id"]]


async def test_two_tables_of_one_name_are_told_apart_by_how_each_is_qualified(author):
    db, _info = author
    async with db.acquire() as conn:
        await conn.execute_core(
            update(registered_tables)
            .where(registered_tables.c.table_name == "staff")
            .values(table_name="orders", schema_name="people")
        )
        assert await domain_guard.view_read_domains(conn, ORDERS) == {"sales"}
        theirs = "SELECT ssn FROM hr.orders"
        assert await domain_guard.view_read_domains(conn, theirs) == {"hr"}
        # Said by its name alone it may be either.
        either = "SELECT id FROM orders"
        assert await domain_guard.view_read_domains(conn, either) == {"hr", "sales"}
