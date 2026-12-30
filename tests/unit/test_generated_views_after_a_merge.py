# Copyright (c) 2026 Kenneth Stott
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2281 (amended 2026-12-29, A GENERATED VIEW'S SQL IS NOT EDITED), REQ-1318: a merge or a deploy
writes each generated view's definition again from what generates it in the target, in its own
transaction, and its plan names the same views and leaves nothing written. A view it would leave
with nothing to generate it refuses the load. Two environments in a real control plane."""

# Requirements: REQ-2281, REQ-1318, REQ-1496

from __future__ import annotations

import pytest
from sqlalchemy import insert, select, update

from provisa.core import env_merge
from provisa.core.env_deploy import DeployError, deploy_tree
from provisa.core.env_files import kind_path
from provisa.core.env_project import KIND_DIRS, project
from provisa.core.environments import org_schema
from provisa.core.models import DERIVED_SOURCE_ID, Metric
from provisa.core.repositories import metric as metric_repo
from provisa.core.schema_org import registered_tables, sources
from tests.unit.test_library_tags_stay_with_their_environment import (  # noqa: F401
    DEV,
    ORG,
    envs,
)
from tests.unit.test_metric_refused_at_save import _stock

STALE = "SELECT 1 AS revenue"


def _revenue(expression: str = "SUM(orders.amount)") -> Metric:
    return Metric(name="revenue", expression=expression, visible_to=[])


async def _view(db, sql: str = STALE, **given) -> int:
    """View ``sales_figures`` of domain sales, composed of metric revenue unless ``given``."""
    async with db.acquire() as conn:
        held = await conn.execute_core(
            select(sources.c.id).where(sources.c.id == DERIVED_SOURCE_ID)
        )
        if held.first() is None:
            await conn.execute_core(insert(sources).values(id=DERIVED_SOURCE_ID, type="derived"))
        return await conn.insert_returning(
            registered_tables,
            {
                "source_id": DERIVED_SOURCE_ID,
                "domain_id": "sales",
                "schema_name": "views",
                "table_name": "sales_figures",
                "view_sql": sql,
                "view_metrics": {"metrics": ["revenue"], "dimensions": [], "filters": []},
                **given,
            },
            returning="id",
        )


async def _sql(db) -> str | None:
    async with db.acquire() as conn:
        return (
            await conn.execute_core(
                select(registered_tables.c.view_sql).where(
                    registered_tables.c.table_name == "sales_figures"
                )
            )
        ).scalar_one_or_none()


async def _path(db, schema: str, name: str) -> str:
    async with db.acquire() as conn:
        tree = await project(conn, schema)
    [path] = [p for p, b in tree.items() if name in (b.get("table_name"), b.get("name"))]
    return path


async def test_a_merge_writes_a_stale_definition_again_and_its_plan_says_so(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod, _revenue())
    await _view(prod)
    plan = await env_merge.plan_merge(prod, ORG, None, DEV)
    assert await _sql(dev) is None  # a plan leaves nothing written
    report = await env_merge.merge_model(prod, ORG, None, DEV)
    written = await _sql(dev)
    assert written is not None and written != STALE and "amount" in written
    assert len(report.regenerated) == 1 and "sales_figures" in report.regenerated[0]
    assert plan.regenerated == report.regenerated
    assert plan.as_dict()["regenerated"] == report.regenerated


async def test_a_view_is_generated_from_the_targets_own_metric(envs):  # noqa: F811
    """A selection leaves the target's metric as it is, so the source's SQL is not the view's."""
    prod, dev = envs
    await _stock(prod, _revenue())
    await _stock(dev, _revenue("AVG(orders.amount)"))
    await _view(prod, "SELECT SUM(orders.amount) AS revenue FROM orders")
    path = await _path(prod, org_schema(ORG), "sales_figures")
    await env_merge.merge_model(prod, ORG, None, DEV, selection=[path])
    written = await _sql(dev)
    assert written is not None and "AVG" in written and "SUM" not in written


async def test_a_definition_that_does_not_differ_is_not_written(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod, _revenue())
    view = await _view(prod)
    await env_merge.merge_model(prod, ORG, None, DEV)
    async with prod.acquire() as conn:
        await conn.execute_core(
            update(registered_tables)
            .where(registered_tables.c.id == view)
            .values(view_sql=await _sql(dev))
        )
    assert (await env_merge.merge_model(prod, ORG, None, DEV)).regenerated == []


async def test_a_deploy_writes_it_again_too(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod, _revenue())
    await _view(prod)
    async with prod.acquire() as conn:
        tree = await project(conn, org_schema(ORG))
    report = await deploy_tree(prod, ORG, DEV, tree, ref="test")
    assert len(report.regenerated) == 1
    assert await _sql(dev) != STALE


async def test_a_load_that_leaves_a_view_without_its_metric_is_refused(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod)
    await _stock(dev, _revenue())
    await _view(dev)
    path = await _path(dev, org_schema(ORG, DEV), "revenue")
    for merge in (env_merge.plan_merge, env_merge.merge_model):
        with pytest.raises(DeployError, match="sales_figures.*unknown metric 'revenue'"):
            await merge(prod, ORG, None, DEV, removals=True, selection=[path])
    async with dev.acquire() as conn:
        assert [m["name"] for m in await metric_repo.list_all(conn)] == ["revenue"]


async def test_a_view_that_could_not_be_generated_before_does_not_refuse_a_load(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod, _revenue())
    await _stock(dev)
    await _view(dev, view_metrics={"metrics": ["lost"], "dimensions": [], "filters": []})
    await env_merge.merge_model(prod, ORG, None, DEV)
    assert await _sql(dev) == STALE


async def test_an_adopted_view_is_refused_without_its_entity(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod)
    await _view(
        prod,
        "SELECT h.hub_key FROM entities.party AS h",
        view_metrics=None,
        materialize=True,
        golden_record={"entity": "party", "made_by": "ann", "made_at": "2026-12-30T10:00:00+00:00"},
    )
    for merge in (env_merge.plan_merge, env_merge.merge_model):
        with pytest.raises(DeployError, match="sales_figures.*entity 'party'"):
            await merge(prod, ORG, None, DEV)
    assert await _sql(dev) is None


async def test_a_selected_view_brings_the_metric_it_is_composed_of(envs):  # noqa: F811
    prod, dev = envs
    await _stock(prod, _revenue())
    await _view(prod)
    path = await _path(prod, org_schema(ORG), "sales_figures")
    report = await env_merge.merge_model(prod, ORG, None, DEV, selection=[path])
    assert any(p.endswith("revenue.yaml") for p in report.pulled_in)
    async with dev.acquire() as conn:
        assert [m["name"] for m in await metric_repo.list_all(conn)] == ["revenue"]


def test_a_selected_adopted_view_brings_its_entitys_term():
    party, order = (kind_path(KIND_DIRS["glossary_terms"], n) for n in ("party", "order"))
    view = "sales/tables/golden_party.yaml"
    source = {
        view: {"table_name": "golden_party", "golden_record": {"entity": "party"}},
        party: {"name": "party", "entity": [{"name": "party"}]},
        order: {"name": "order"},
    }
    needed = env_merge.requirements(view, source[view], source)
    assert party in needed and order not in needed
