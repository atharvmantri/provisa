# Copyright (c) 2026 Kenneth Stott
# Canary: 3f6b2d1e-8a4c-4e7b-9c15-d27a60e4b8f3
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.


"""REQ-2281 (ONE CANONICAL MDM TABLE; Context Health): a row of a canonical MDM crosswalk table
whose entity is empty or names no entity in service is listed with the rows not applied, as
``unknown_entity``, once: by the build of the first entity in service by name. REQ-2378: a
relationship a configuration declares on a computed column is registered, since a computed column
can be joined on."""

# Requirements: REQ-2281, REQ-2378

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
from typing import Any

import pytest
import sqlglot
from sqlalchemy import insert, select

from provisa.core import secrets_store
from provisa.core.config_loader import parse_config_dict, seed_config
from provisa.core.database import Database
from provisa.core.repositories import relationship as rel_repo
from provisa.core.schema_org import relationships, sources
from provisa.entities.crosswalk import REFUSALS, UNKNOWN_ENTITY
from provisa.entities.crosswalk_store import Marked, crosswalks_of
from provisa.entities.plans import EntityPlan
from provisa.entities.runner import read_crosswalk_refusals
from tests.unit import test_entities_crosswalk
from tests.unit.test_entities_crosswalk import Built, _fill, _plan, customer

#: The source tables and crosswalk tables of test_entities_crosswalk, on DuckDB.
con = test_entities_crosswalk.con

# -- rows naming no entity -------------------------------------------------------------------------


def _listing(plan: EntityPlan, *entities: str) -> EntityPlan:
    """``plan`` as the build that lists the rows naming none of ``entities``."""
    return dataclasses.replace(
        plan,
        crosswalks=tuple(dataclasses.replace(w, entities=entities) for w in plan.crosswalks),
    )


def _refusals(built: Built) -> list[tuple]:
    rows = asyncio.run(read_crosswalk_refusals(built.store, "party", ["mdm"]))
    return sorted(
        ((r["entity"] or "", r["reason"], r["record"], r["master_id"] or "") for r in rows)
    )


_STRAYS = (
    (None, "M-1", "salesforce", "customers", '["id"]', "[42]"),
    ("", "M-2", "salesforce", "customers", '["id"]', "[42]"),
    ("parti", "M-3", "salesforce", "customers", '["id"]', "[43]"),
    ("Party", "M-4", "salesforce", "customers", '["id"]', "[43]"),
    # Two misspellings of one record and master id are two rows.
    ("pary", "M-5", "salesforce", "customers", '["id"]', "[44]"),
    ("prty", "M-5", "salesforce", "customers", '["id"]', "[44]"),
    # No master id either: the entity is said first.
    ("nobody", None, "salesforce", "customers", '["id"]', "[44]"),
)


def test_unknown_entity_is_the_first_reason():
    assert REFUSALS[0] == UNKNOWN_ENTITY == "unknown_entity"


def test_a_row_naming_no_entity_in_service_is_listed_with_the_entity_it_names(con):
    _fill(
        con,
        *_STRAYS,
        customer("M-6", "[42]"),
        # Another entity's row is that entity's build's, never one naming none.
        ("product", "P-1", "salesforce", "leads", '["id"]', "[1]"),
    )
    built = Built(con, _listing(_plan("mdm_crosswalk"), "party", "product"))
    said = 'salesforce.customers ["id"] = '
    assert _refusals(built) == [
        ("", UNKNOWN_ENTITY, f"{said}[42]", "M-1"),
        ("", UNKNOWN_ENTITY, f"{said}[42]", "M-2"),
        ("Party", UNKNOWN_ENTITY, f"{said}[43]", "M-4"),
        ("nobody", UNKNOWN_ENTITY, f"{said}[44]", ""),
        ("parti", UNKNOWN_ENTITY, f"{said}[43]", "M-3"),
        ("pary", UNKNOWN_ENTITY, f"{said}[44]", "M-5"),
        ("prty", UNKNOWN_ENTITY, f"{said}[44]", "M-5"),
    ]


def test_a_build_that_does_not_list_them_lists_none(con):
    _fill(con, *_STRAYS, customer("M-6", "[42]"))
    assert _refusals(Built(con, _plan("mdm_crosswalk"))) == []


def test_they_are_listed_where_the_listing_entity_has_no_row_of_its_own(con):
    _fill(con, ("parti", "M-3", "salesforce", "customers", '["id"]', "[43]"))
    built = Built(con, _listing(_plan("mdm_crosswalk"), "party"))
    assert _refusals(built) == [
        ("parti", UNKNOWN_ENTITY, 'salesforce.customers ["id"] = [43]', "M-3")
    ]


def test_an_entitys_own_refusals_name_it(con):
    _fill(con, customer("M-8", "[1000]"))
    built = Built(con, _listing(_plan("mdm_crosswalk"), "party"))
    assert _refusals(built) == [
        ("party", "unknown_key", 'salesforce.customers ["id"] = [1000]', "M-8")
    ]


def test_the_entity_coming_into_service_clears_its_rows(con):
    _fill(con, ("parti", "M-3", "salesforce", "customers", '["id"]', "[43]"))
    built = Built(con, _listing(_plan("mdm_crosswalk"), "party"))
    assert len(_refusals(built)) == 1
    built.refresh(_listing(_plan("mdm_crosswalk"), "parti", "party"), at="2026-12-24 11:00:00")
    assert _refusals(built) == []


def test_each_crosswalk_carries_the_entities_its_build_lists_against():
    marked = [Marked(7, "mdm", "src", "mdm_crosswalk", "mdm", ("e", "m", "s", "t", "c", "k"))]

    async def node(table: dict) -> sqlglot.exp.Table:
        return sqlglot.exp.table_(table["table_name"], quoted=True)

    for entities in (("party", "product"), None):
        walks, _fed = asyncio.run(crosswalks_of(marked, [], {}, node, entities))
        assert [w.entities for w in walks] == [entities]


# -- a relationship on a computed column -----------------------------------------------------------


@pytest.fixture(autouse=True)
def no_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    @contextlib.asynccontextmanager
    async def _unbound():
        yield

    monkeypatch.setattr(secrets_store, "bound_to_request_org", _unbound)


@pytest.fixture
async def db(control_plane) -> Database:
    plane = control_plane.org()
    async with plane.acquire() as conn:
        await conn.execute_core(insert(sources).values(id="__derived__", type="postgresql"))
    return plane


def _table(name: str, columns: tuple[str, ...], computed: list[dict] | None = None) -> dict:
    return {
        "source_id": "shop-db",
        "domain_id": "shop",
        "schema": "public",
        "table": name,
        "columns": [{"name": c, "data_type": "varchar", "visible_to": ["clerk"]} for c in columns],
        "computed_columns": computed or [],
    }


_HASHED = {"name": "record_hash", "expression": "md5(country || '|' || vendor_no)"}


def _raw(*declared: dict) -> dict:
    return {
        "sources": [
            {"id": "shop-db", "type": "postgresql", "host": "h", "port": 5432, "database": "d"}
        ],
        "domains": [{"id": "shop"}],
        "roles": [
            {
                "id": "clerk",
                "description": "Test role.",
                "capabilities": [],
                "domain_access": ["shop"],
            }
        ],
        "tables": [
            _table("vendors", ("country", "vendor_no", "name"), [_HASHED]),
            _table("xref", ("master_id", "record_hash")),
        ],
        "relationships": list(declared),
    }


def _rel(**fields: Any) -> dict:
    return {
        "id": "xref-vendor",
        "source_table_id": "xref",
        "target_table_id": "vendors",
        "source_column": "record_hash",
        "target_column": "record_hash",
        "cardinality": "many-to-one",
        **fields,
    }


async def _stored(db: Database) -> dict[str, tuple[str, str | None]]:
    async with db.acquire() as conn:
        rows = await conn.execute_core(
            select(relationships.c.id, relationships.c.source_column, relationships.c.target_column)
        )
        return {r.id: (r.source_column, r.target_column) for r in rows.fetchall()}


@pytest.mark.parametrize(
    "fields",
    [
        {},
        # The computed column at the source end.
        {
            "source_table_id": "vendors",
            "target_table_id": "xref",
            "cardinality": "one-to-many",
        },
    ],
    ids=["target", "source"],
)
async def test_a_relationship_on_a_computed_column_is_registered(db: Database, fields: dict):
    async with db.acquire() as conn:
        await seed_config(parse_config_dict(copy.deepcopy(_raw(_rel(**fields)))), conn)
    assert await _stored(db) == {"xref-vendor": ("record_hash", "record_hash")}


async def test_a_name_neither_registered_nor_computed_is_still_refused(db: Database):
    async with db.acquire() as conn:
        with pytest.raises(rel_repo.ColumnNotRegistered, match="'vendors'"):
            await seed_config(
                parse_config_dict(copy.deepcopy(_raw(_rel(target_column="record_md5")))), conn
            )
    assert await _stored(db) == {}
