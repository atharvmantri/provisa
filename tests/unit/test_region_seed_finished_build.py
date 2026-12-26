# Copyright (c) 2026 Kenneth Stott
# Canary: 4672b68d-2001-48cf-a222-d908a032edfd
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A regions demo carries a view's build record only when it names a finished build (REQ-2006).

demo_region_seed._write_records, which lands a region's seed into its template and copies the
template's record into a sandbox, cleared every record's definition version. A record naming
rows no finished build wrote (``unfinished:`` or ``building:``) then read as rows copied in from
another org, good as built, and the view's log was taken over with it. The demo in no regions
carries only finished builds (demo_replicas._log_builds); a region's carrier now does the same."""

# Requirements: REQ-2006

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import insert, select

from provisa.api import demo_region_seed
from provisa.core.schema_org import mv_build_state

_FROM = "rgnseedtpl"
_TO = "rgnseedsbx"
_MV = "view-views.view_order_margins"
_BUILT_AT = datetime(2026, 12, 20, tzinfo=UTC)


@pytest.fixture
async def states(control_plane):
    """A region's state store of the org the record is read from and of the one it lands in."""
    from provisa.core.db import init_schema
    from tests.pg_control_plane import SCHEMA_SQL

    dbs = {}
    for org in (_FROM, _TO):
        await init_schema(control_plane.org(org), SCHEMA_SQL, org_id=org)
        dbs[org] = control_plane.org(org, holds="state")
    return dbs


async def _record(db, status: str, version: str, error: str | None = None) -> None:
    """The record of the build of the view's stored rows, as the region's node wrote it."""
    async with db.acquire() as conn:
        await conn.execute_core(
            insert(mv_build_state).values(
                mv_id=_MV,
                region="eu",
                status=status,
                last_refresh_at=_BUILT_AT,
                built_at=_BUILT_AT,
                row_count=12,
                last_error=error,
                writer="template-node:1",
                lease_until=_BUILT_AT + timedelta(minutes=5),
                materialized_definition_version=version,
                log_since="whole",
            )
        )


async def _carried(states) -> list:
    _replicas, views = await demo_region_seed._records(states[_FROM])
    await demo_region_seed._write_records(states[_TO], [], views, replace_replicas=False)
    async with states[_TO].acquire() as conn:
        return (await conn.execute_core(select(mv_build_state))).fetchall()


@pytest.mark.parametrize("marked", ["unfinished:", "building:"])
@pytest.mark.parametrize("status", ["stale", "refreshing", "fresh"])
@pytest.mark.asyncio
async def test_a_record_naming_no_finished_build_is_not_carried(states, marked, status):
    """Rows no finished build wrote are nobody's: no record says what they are of, so the view is
    built where it lands, and its log is not taken over."""
    await _record(states[_FROM], status, f"{marked}the template's definition", "it failed")
    # What the landing org recorded of the view before: replaced, as any carried record is.
    await _record(states[_TO], "fresh", "the landing org's definition")

    assert await _carried(states) == []


@pytest.mark.parametrize(
    ("status", "error"),
    [("stale", "the server cannot confirm its sources"), ("refreshing", None)],
)
@pytest.mark.asyncio
async def test_a_finished_build_is_carried_stale_whatever_its_last_refresh_said(
    states, status, error
):
    """A last refresh that wrote nothing leaves the record naming the finished build its rows are
    of. That refresh is the template's: neither its error nor its claim is carried."""
    await _record(states[_FROM], status, "the template's definition", error)

    [row] = await _carried(states)

    assert (row.status, row.last_error, row.writer, row.lease_until) == ("stale", None, None, None)
    assert row.materialized_definition_version is None
    assert (row.built_at, row.row_count, row.log_since) == (_BUILT_AT, 12, "whole")


@pytest.mark.asyncio
async def test_a_fresh_build_is_carried_fresh(states):
    await _record(states[_FROM], "fresh", "the template's definition")

    [row] = await _carried(states)

    assert (row.status, row.last_error, row.writer, row.lease_until) == ("fresh", None, None, None)
    assert row.materialized_definition_version is None
    assert (row.built_at, row.log_since) == (_BUILT_AT, "whole")
