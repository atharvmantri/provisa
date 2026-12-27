# Copyright (c) 2026 Kenneth Stott
# Canary: 68045bfa-ac20-4ff9-943f-6b973a882aab
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.
# ruff: noqa: F811 -- a fixture imported here is redefined by each test that takes it

"""A read of a materialized view that is out of date is answered from the rows it holds, and starts
its rebuild in the background; one never built answers no rows where its table says so.

The rebuilds run through the real registry, refresh and region's record, on a worker the test runs
by hand."""

# Requirements: REQ-860, REQ-1922, REQ-2224

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
import sqlglot
from sqlalchemy import update

from provisa.core.models import READ_WAIT_NO_ROWS
from provisa.core.schema_org import mv_build_state
from provisa.federation.query_residency import ViewAgeUnknown, note_stored_views
from provisa.mv import view_rebuild
from provisa.mv.models import BitemporalSpec, MVStatus
from tests.helpers import stand_in_plan
from tests.unit.test_redefined_view_refused import (  # noqa: F401 -- the fixture
    _build_model,
    _built,
    _run_started,
    recorded,
)
from tests.unit.test_view_builds_by_definition import (  # noqa: F401 -- the fixtures
    TRANSFORM,
    model,
    org,
    rebuilt,
)

pytestmark = pytest.mark.unit

_VIEW = "views.low"


@pytest.fixture
async def view(recorded, monkeypatch):
    """The view, built, with nothing asked for."""
    monkeypatch.setattr(view_rebuild, "_ASKED", set())
    monkeypatch.setattr(view_rebuild, "_FAILED", {})
    await recorded.save(_VIEW, TRANSFORM)
    await _build_model(recorded)
    await _built(recorded, _VIEW)
    recorded.started.clear()
    return recorded.mv(_VIEW)


async def _read(org: Any) -> Any:
    """What every read of the view's stored rows passes before it runs."""
    plan = stand_in_plan(stored_views=(org.mv(_VIEW).id,))
    await note_stored_views(org.state, plan)
    return plan


def _expire(mv: Any) -> float:
    mv.last_refresh_at -= mv.refresh_interval + 1
    return mv.last_refresh_at


async def test_a_read_within_its_ttl_starts_nothing(recorded, view) -> None:
    await _read(recorded)
    assert recorded.started == []


@pytest.mark.parametrize("why", ["past its TTL", "an input changed"])
async def test_a_read_out_of_date_is_answered_and_starts_one_rebuild(recorded, view, why) -> None:
    before = view.built_at
    if why == "past its TTL":
        _expire(view)
    else:
        view.status = MVStatus.STALE
    for _ in range(3):
        plan = await _read(recorded)
        assert view.name in plan.views_read  # answered, dated by the build it holds
    assert len(recorded.started) == 1
    await _run_started(recorded)
    assert view.status == MVStatus.FRESH and view.built_at > before
    await _read(recorded)
    assert recorded.started == []


async def test_a_failed_rebuild_waits_before_it_is_asked_for_again(
    recorded, view, monkeypatch
) -> None:
    async def fails(_engine, mv, registry, **_kw):
        registry.mark_refresh_failed(mv.id, "its source did not answer")

    monkeypatch.setattr("provisa.mv.refresh.refresh_mv", fails)
    clock = SimpleNamespace(now=1000.0 + view.last_refresh_at + view.refresh_interval)
    monkeypatch.setattr(view_rebuild.time, "time", lambda: clock.now)
    await _read(recorded)
    await _run_started(recorded)
    assert view.last_error == "its source did not answer"
    assert view.name in (await _read(recorded)).views_read  # the old rows still answer
    assert recorded.started == []

    from provisa.federation.replica_state import retry_policy

    clock.now += retry_policy().wait(1) + 1
    await _read(recorded)
    assert len(recorded.started) == 1


async def test_rows_another_worker_built_since_are_taken(recorded, view, model, monkeypatch):
    _expire(view)
    later = datetime.now(UTC)
    async with model.acquire() as conn:
        await conn.execute_core(
            update(mv_build_state)
            .where(mv_build_state.c.mv_id == view.id)
            .values(status="fresh", last_refresh_at=later, built_at=later)
        )
    built: list[str] = []

    async def builds(_engine, mv, _registry, **_kw):
        built.append(mv.id)

    monkeypatch.setattr("provisa.mv.refresh.refresh_mv", builds)
    await _read(recorded)
    await _run_started(recorded)
    assert built == [] and view.last_refresh_at == later.timestamp()


@pytest.mark.parametrize("what", ["switched off", "bitemporal", "a calendar's", "being rebuilt"])
async def test_a_read_starts_no_rebuild_that_is_not_its_to_start(recorded, view, what) -> None:
    """A version log and a calendar's windows are built on their own schedule: a read adds none."""
    _expire(view)
    if what == "switched off":
        view.enabled = False
    elif what == "bitemporal":
        view.bitemporal = BitemporalSpec(key=("id",), mode="delta")
    elif what == "a calendar's":
        view.calendar = "fiscal"
    else:
        view.status = MVStatus.REFRESHING
    await _read(recorded)
    assert recorded.started == []


# --- never built ----------------------------------------------------------------------------------


@pytest.fixture
async def unbuilt(recorded, monkeypatch):
    """A view saved and never built, whose table's setting the test states."""
    monkeypatch.setattr(view_rebuild, "_ASKED", set())
    await recorded.save(_VIEW, TRANSFORM)
    await _build_model(recorded)
    recorded.started.clear()

    def says(read_wait: int | None) -> None:
        column = SimpleNamespace(
            name="id", data_type="integer", native_filter_type=None, embedding=False
        )
        schema, name = _VIEW.split(".")
        table = SimpleNamespace(
            schema_name=schema, table_name=name, read_wait=read_wait, columns=[column]
        )

        async def tables(_state):
            return [table]

        monkeypatch.setattr("provisa.federation.registry_view.registered_tables", tables)

    return says


async def test_one_never_built_answers_no_rows_where_its_table_says_so(recorded, unbuilt) -> None:
    unbuilt(READ_WAIT_NO_ROWS)
    mv = recorded.mv(_VIEW)
    dialect = recorded.state.federation_engine.dialect
    tree = sqlglot.parse_one(f"SELECT id FROM {mv.stored_table().sql(dialect=dialect)}", dialect)
    plan = stand_in_plan(stored_views=(mv.id,), physical_tree=tree, engine_explain=None)
    await note_stored_views(recorded.state, plan)
    assert plan.no_rows_yet  # which keeps the answer out of the response cache
    assert recorded.engine.con.execute(plan.physical_sql).fetchall() == []
    assert len(recorded.started) == 1  # and its first build is asked for


async def test_one_never_built_is_refused_otherwise(recorded, unbuilt) -> None:
    unbuilt(None)
    with pytest.raises(ViewAgeUnknown):
        await _read(recorded)
