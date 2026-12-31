"""Temporary proof for main-red-960796-1; removed in the next commit: the named test with a full
collection coming due inside the budget, on the worker's heap as it is and as the fixture has it."""

import gc

import pytest

from tests.unit import test_demo_visits
from tests.unit.test_demo_visits import plane  # noqa: F401


def _collects(monkeypatch, control_plane):
    def pool():
        gc.collect()
        return control_plane.platform

    monkeypatch.setattr("provisa.api.admin.orgs_router._admin_pool", pool)


@pytest.mark.parametrize("n", range(8))
async def test_heap_as_it_is(control_plane, monkeypatch, n):
    _collects(monkeypatch, control_plane)
    await test_demo_visits.test_a_visit_outlives_its_sandbox(control_plane)


@pytest.mark.parametrize("n", range(8))
async def test_heap_frozen(plane, monkeypatch, n):  # noqa: F811
    _collects(monkeypatch, plane)
    await test_demo_visits.test_a_visit_outlives_its_sandbox(plane)
