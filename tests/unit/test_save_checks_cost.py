# Copyright (c) 2026 Kenneth Stott
# Canary: 7c1e5f0a-3b2d-4e8f-9a61-2d4b8c0e7f35
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What the checks of a save cost (REQ-2438, REQ-2320).

A table save compiles only the metrics that read what it saves, each once, and reads the model for
none when no metric does; what it refuses is unchanged. The column check after it opens one engine
per kind of source, and calls no API to list a table's columns."""

# Requirements: REQ-2438, REQ-2320

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from provisa.api.admin import schema_mutation, schema_mutation_ops
from provisa.compiler import metric_expand
from provisa.core.repositories import metric as metric_repo
from provisa.core.models import Metric
from tests.unit.table_version import as_read
from tests.unit.test_metric_refused_at_save import (
    NOT_COMPILED,
    _column,
    _hold,
    _table,
    model,  # noqa: F401 -- the fixture
)
from tests.unit.test_rebuild_overtaken import state  # noqa: F401 -- the fixture
from tests.unit.test_source_setup_outcomes import DEV, ORG, envs  # noqa: F401 -- the fixture
from tests.unit.test_table_save_atomic import _info, _served, plane  # noqa: F401 -- fixtures


@pytest.fixture
def counted(monkeypatch) -> SimpleNamespace:
    """How often each metric is compiled, and how often the model is read to compile them."""
    from provisa.entities import views

    seen = SimpleNamespace(compiled=Counter(), reads=0)
    compile_one, sync = metric_expand._compile_metric, views.sync

    def _compile(name, *args, **kwargs):
        seen.compiled[name] += 1
        return compile_one(name, *args, **kwargs)

    async def _sync(conn):  # the first step of each read of the model the metrics compile over
        seen.reads += 1
        return await sync(conn)

    monkeypatch.setattr(metric_expand, "_compile_metric", _compile)
    monkeypatch.setattr(views, "sync", _sync)
    return seen


def _orders(alias: str = "bookings", seats: str = "seats"):
    return _table("orders", _column("id"), _column("qty", alias=seats), alias=alias)


async def _update(db, changed):
    return await schema_mutation.Mutation().update_table(_info(), await as_read(db, changed))


# --- the metrics a table save compiles ----------------------------------------------------------


async def test_a_save_no_metric_reads_compiles_none_and_reads_no_model(model, counted):  # noqa: F811
    await _hold(model, refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    assert (counted.compiled, counted.reads) == (Counter(), 0)


async def test_a_registration_no_metric_reads_compiles_none(model, counted):  # noqa: F811
    await _hold(model, refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await schema_mutation_ops.register_table(_info(), _table("fees", _column("id")))
    assert made.success, made.message
    assert (counted.compiled, counted.reads) == (Counter(), 0)


@pytest.mark.parametrize("read_as", ["SUM(orders.qty)", "SUM(bookings.seats)"])
async def test_a_save_compiles_each_metric_reading_the_table_once(model, counted, read_as):  # noqa: F811
    await _hold(model, booked=read_as, refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    assert counted.compiled == Counter({"booked": 1})


async def test_a_registration_compiles_each_metric_reading_the_table_once(model, counted):  # noqa: F811
    await _hold(model, booked="SUM(bookings.seats)", refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await schema_mutation_ops.register_table(_info(), _orders())
    assert made.success, made.message
    assert counted.compiled == Counter({"booked": 1})


async def test_a_metric_joining_tables_is_compiled_whichever_table_is_saved(model, counted):  # noqa: F811
    """Its join path may run through the table saved."""
    await _hold(model, net="SUM(bookings.seats) / SUM(refunds.amount)")
    counted.compiled.clear()
    made = await schema_mutation_ops.register_table(_info(), _table("fees", _column("id")))
    assert made.success, made.message
    assert counted.compiled == Counter({"net": 1})


async def test_a_metric_composed_of_one_reading_the_table_is_compiled(model, counted):  # noqa: F811
    await _hold(model, booked="SUM(bookings.seats)")
    await _hold(model, twice="2 * metric('booked')", refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    assert counted.compiled == Counter({"booked": 1, "twice": 1})


async def test_a_metric_reading_no_registered_table_is_compiled(model, counted):  # noqa: F811
    """An entity view's or a Class's table is the build's to derive: any save may change it."""
    async with model.acquire() as conn:
        await metric_repo.upsert(
            conn, Metric(name="seen", expression="COUNT(somewhere.id)", visible_to=["support"])
        )
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    # No table here is named so: it does not compile, as saved nor as it was.
    assert counted.compiled == Counter({"seen": 2})


# --- what a table save refuses, unchanged --------------------------------------------------------


@pytest.mark.parametrize(
    "changed", [_orders(alias="journeys"), _orders(seats="places")], ids=["table", "column"]
)
async def test_a_rename_that_breaks_a_metric_is_still_refused(model, counted, changed):  # noqa: F811
    await _hold(model, booked="SUM(bookings.seats)")
    counted.compiled.clear()
    result = await _update(model, changed)
    assert (result.success, result.code) == (False, NOT_COMPILED), result.message
    assert "metric 'booked'" in result.message
    assert counted.compiled == Counter({"booked": 2})  # once as saved, once as it was


async def test_a_registration_under_another_alias_that_breaks_a_metric_is_refused(model):  # noqa: F811
    await _hold(model, booked="SUM(bookings.seats)")
    result = await schema_mutation_ops.register_table(_info(), _orders(alias="journeys"))
    assert (result.success, result.code) == (False, NOT_COMPILED), result.message


async def test_a_metric_that_did_not_compile_before_does_not_refuse_the_save(model, counted):  # noqa: F811
    await _hold(model, broken="SUM(bookings.missing)", refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    assert counted.compiled == Counter({"broken": 2})


async def test_a_metric_elsewhere_that_does_not_compile_does_not_refuse_the_save(model, counted):  # noqa: F811
    await _hold(model, broken="SUM(refunds.missing)")
    counted.compiled.clear()
    made = await _update(model, _orders())
    assert made.success, made.message
    assert counted.compiled == Counter()


async def test_a_metric_save_checks_every_metric(model, counted):  # noqa: F811
    await _hold(model, booked="SUM(bookings.seats)", refunded="SUM(refunds.amount)")
    counted.compiled.clear()
    result = await schema_mutation.Mutation().update_metric(
        _info(), metric_input(name="booked", expression="SUM(orders.qty)")
    )
    assert result.success, result.message
    assert counted.compiled == Counter({"booked": 1, "refunded": 1})


def metric_input(**kw: Any):
    from provisa.api.admin.types import MetricInput

    return MetricInput(**kw)
