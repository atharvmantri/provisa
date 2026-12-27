# Copyright (c) 2026 Kenneth Stott
# Canary: 5d1f7b39-2c84-4e6a-b0f3-8a9e6c2d41b7
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2491: the engine's walk of a code source whose code is not prepared refuses only the tables
it would attach. A table that declares a landing TTL is read from its landed rows, so a Cosmos DB
source whose account key is written in the config (no reference, so refused its code) still
answers its landed tables."""

# Requirements: REQ-2491, REQ-2267

from __future__ import annotations

from types import SimpleNamespace

import pytest

from provisa.federation.native_backend import _lands

pytestmark = pytest.mark.unit


def _state(*tables: dict, source_ttl: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        tables=list(tables),
        source_types={"cosmos": "cosmosdb"},
        source_cache={"cosmos": {"cache_ttl": source_ttl}},
        replica_routes=SimpleNamespace(floored=set(), kept_for_good=set()),
    )


def _table(name: str, cache_ttl: int | None) -> dict:
    return {
        "id": 1,
        "source_id": "cosmos",
        "schema_name": "shop",
        "table_name": name,
        "cache_ttl": cache_ttl,
    }


def test_a_table_with_a_landing_ttl_lands():
    assert _lands(_state(_table("customers", 60)), "cosmos", "shop", "customers")


def test_a_table_with_its_sources_landing_ttl_lands():
    state = _state(_table("customers", None), source_ttl=60)
    assert _lands(state, "cosmos", "shop", "customers")


@pytest.mark.parametrize("cache_ttl", [0, None])
def test_a_table_read_live_does_not_land(cache_ttl):
    assert not _lands(_state(_table("customers", cache_ttl)), "cosmos", "shop", "customers")


def test_a_table_the_registry_does_not_hold_does_not_land():
    assert not _lands(_state(_table("customers", 60)), "cosmos", "shop", "orders")
    assert not _lands(SimpleNamespace(), "cosmos", "shop", "customers")
