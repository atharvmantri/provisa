# Copyright (c) 2026 Kenneth Stott
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2281 (amended 2026-12-29, ADOPTION ADMITS THE ENTITY TO THE MODEL), REQ-2141 (ADOPTED
ENTITIES): an adopted view is a table of its entity's Class when the entity has attributes, and of
no Class when it has none. The adoption decides it, never the view's name. A real control plane."""

# Requirements: REQ-2141, REQ-2281

from __future__ import annotations

import pytest
from sqlalchemy import insert, select

from provisa.core.models import DERIVED_SOURCE_ID, Column, GoldenRecord, Table
from provisa.core.repositories import glossary as glossary_repo
from provisa.core.repositories import table as table_repo
from provisa.core.schema_org import registered_tables, sources
from provisa.entities import golden, groundings, store
from tests.unit.test_entity_owned_properties import _conn, _ground, _table, _term

NAMES = ["customer", "golden_records", "vendor"]


def _adopted(name: str, columns: list[dict], *, marked: bool = True, **kw) -> Table:
    """The view a domain gets when it adopts entity customer's records as ``name``."""
    made = GoldenRecord(entity="customer", made_by="ann", made_at="2026-12-30T10:00:00+00:00")
    given = {
        "source_id": DERIVED_SOURCE_ID,
        "domain_id": "crm",
        "schema_name": "views",
        "table_name": name,
        "view_sql": golden.record_sql("customer", columns),
        "materialize": True,
        "columns": [
            Column(
                name=n, data_type="varchar", visible_to=["viewer"], is_primary_key=n == "hub_key"
            )
            for n in golden.column_names(columns)
        ],
        "golden_record": made if marked else None,
        **kw,
    }
    return Table(**given)


async def _entity(conn, *, attributes: bool) -> int:
    """Entity customer, its names read from crm customers, which its Class grounds; with
    ``attributes`` the table has a column that is neither its key nor a name."""
    customer = await _term(conn, "customer")
    more = ("city",) if attributes else ()
    customers = await _table(
        conn, "customers", "customer_ref", "customer_name", *more, cls=customer
    )
    await _ground(conn, customer, customers, "customer_name", "name")
    await store.create_entity(conn, customer, normalization={}, by="steward")
    # Another Class, so a view may take its name.
    await _table(conn, "vendors", "vendor_ref", cls=await _term(conn, "vendor"))
    held = await conn.execute_core(select(sources.c.id).where(sources.c.id == DERIVED_SOURCE_ID))
    if held.first() is None:
        await conn.execute_core(insert(sources).values(id=DERIVED_SOURCE_ID, type="derived"))
    return customer


async def _columns(conn) -> list[dict]:
    return golden.record_columns("customer", await groundings.entity_sources(conn, "customer"))


async def _class(conn, table_id: int) -> int | None:
    return (
        await conn.execute_core(
            select(registered_tables.c.class_term_id).where(registered_tables.c.id == table_id)
        )
    ).scalar_one()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", NAMES)
async def test_an_adopted_view_is_of_its_entitys_class_whatever_it_is_called(control_plane, name):
    async with _conn(control_plane) as conn:
        customer = await _entity(conn, attributes=True)
        view = await table_repo.upsert(conn, _adopted(name, await _columns(conn)))
        assert await _class(conn, view) == customer
        # Saved again, as its steward's edit or a scan saves it, it is still.
        await table_repo.upsert(conn, _adopted(name, await _columns(conn), description="edited"))
        assert await _class(conn, view) == customer


@pytest.mark.asyncio
@pytest.mark.parametrize("name", NAMES)
async def test_an_entity_without_attributes_is_no_class_when_adopted(control_plane, name):
    async with _conn(control_plane) as conn:
        await _entity(conn, attributes=False)
        view = await table_repo.upsert(conn, _adopted(name, await _columns(conn)))
        assert await _class(conn, view) is None
        conflicts = await glossary_repo.role_conflicts(conn)
    assert view not in {t["table_id"] for t in conflicts["tables"]}


@pytest.mark.asyncio
async def test_it_joins_and_leaves_the_class_as_its_entity_gains_and_loses_attributes(
    control_plane,
):
    from sqlalchemy import delete

    from provisa.core.schema_org import table_columns

    async with _conn(control_plane) as conn:
        customer = await _entity(conn, attributes=False)
        view = await table_repo.upsert(conn, _adopted("records", await _columns(conn)))
        assert await _class(conn, view) is None
        customers = (
            await conn.execute_core(
                select(registered_tables.c.id).where(registered_tables.c.table_name == "customers")
            )
        ).scalar_one()
        await conn.execute_core(
            insert(table_columns).values(
                table_id=customers, column_name="city", data_type="varchar"
            )
        )
        await table_repo.upsert(conn, _adopted("records", await _columns(conn)))
        assert await _class(conn, view) == customer
        await conn.execute_core(
            delete(table_columns).where(
                table_columns.c.table_id == customers, table_columns.c.column_name == "city"
            )
        )
        await table_repo.upsert(conn, _adopted("records", await _columns(conn)))
        assert await _class(conn, view) is None


@pytest.mark.asyncio
async def test_a_view_of_ones_own_over_the_records_is_not_made_one_of_the_class(control_plane):
    """Without the adoption nothing changes: its columns trace to the hub, it joins by its name."""
    async with _conn(control_plane) as conn:
        await _entity(conn, attributes=True)
        columns = await _columns(conn)
        view = await table_repo.upsert(conn, _adopted("golden_records", columns, marked=False))
        assert await _class(conn, view) is None


@pytest.mark.asyncio
async def test_a_term_with_other_attribute_columns_is_reported_not_made_the_class(control_plane):
    async with _conn(control_plane) as conn:
        customer = await _entity(conn, attributes=True)
        orders = await _table(conn, "orders", "order_ref", "remark", cls=await _term(conn, "order"))
        await _ground_plain(conn, customer, orders, "remark")
        view = await table_repo.upsert(conn, _adopted("golden_records", await _columns(conn)))
        assert await _class(conn, view) is None
        conflicts = await glossary_repo.role_conflicts(conn)
    [found] = [t for t in conflicts["tables"] if t["table_id"] == view]
    assert found["term_id"] == customer
    assert [c["table_id"] for c in found["columns"]] == [orders]


async def _ground_plain(conn, term_id: int, table_id: int, column: str) -> None:
    from provisa.core.schema_org import glossary_term_refs

    await conn.execute_core(
        insert(glossary_term_refs).values(term_id=term_id, table_id=table_id, column_name=column)
    )


@pytest.mark.asyncio
async def test_a_class_a_person_gave_the_view_stays(control_plane):
    async with _conn(control_plane) as conn:
        await _entity(conn, attributes=False)
        view = await table_repo.upsert(conn, _adopted("records", await _columns(conn)))
        other = await _term(conn, "trading partner")
        await glossary_repo.ground_table(conn, other, view)
        await table_repo.upsert(conn, _adopted("records", await _columns(conn), description="e"))
        assert await _class(conn, view) == other


@pytest.mark.asyncio
async def test_the_adopted_view_gives_its_entity_no_source(control_plane):
    async with _conn(control_plane) as conn:
        await _entity(conn, attributes=True)
        before = await groundings.entity_sources(conn, "customer")
        await table_repo.upsert(conn, _adopted("golden_records", await _columns(conn)))
        assert await groundings.entity_sources(conn, "customer") == before
