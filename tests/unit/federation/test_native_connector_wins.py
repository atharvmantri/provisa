# Copyright (c) 2026 Kenneth Stott
# Canary: 0c4b8e21-7d63-4a95-b1f2-58e9a6d3c047
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2486 (amended 2026-12-26): an engine that has its own native in-place connector for a
source type keeps it; the built-in code source is the reach only on an engine with none.

The code host types are patched to hold a type each engine reads natively (Elasticsearch on
Trino, PostgreSQL on DuckDB and the PostgreSQL engine), as a built-in type of it would add it."""

# Requirements: REQ-2486

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from provisa.codesource.languages import ATTACHED_CODE_TYPES
from provisa.federation import engine as engine_module
from provisa.federation import trino_connectors
from provisa.federation.codehost_connectors import CodeHost
from provisa.federation.connector_base import ProbeResult


def _source(source_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"{source_type}-src",
        type=SimpleNamespace(value=source_type),
        federation_hints={},
        mapping={"code": {"kind": "builtin"}},
    )


@pytest.fixture
def native_is_also_code(monkeypatch):
    """Elasticsearch and PostgreSQL among the code host types."""
    widened = ATTACHED_CODE_TYPES | {"elasticsearch", "postgresql"}
    monkeypatch.setattr(trino_connectors, "ATTACHED_CODE_TYPES", widened)
    monkeypatch.setattr(engine_module, "ATTACHED_CODE_TYPES", widened)
    return widened


def test_trino_keeps_its_elasticsearch_connector(native_is_also_code):
    connectors = trino_connectors.build_trino_connectors()
    reaches = [c for c in connectors if c.source_type == "elasticsearch"]
    assert [type(c) for c in reaches] == [trino_connectors.TrinoElasticsearchConnector]


def test_trino_engine_reads_elasticsearch_natively(native_is_also_code):
    engine = engine_module.build_trino_engine()
    assert "elasticsearch" not in engine.code_host_types
    chosen = engine.connector_for_source(_source("elasticsearch"))
    assert isinstance(chosen, trino_connectors.TrinoElasticsearchConnector)


def test_a_landing_reach_leaves_the_code_host(native_is_also_code):
    """Trino's reach of an OpenAPI source lands it in PostgreSQL: it reads nothing in place, so
    the code host stays the type's attach."""
    engine = engine_module.build_trino_engine()
    assert "openapi" in engine.code_host_types
    assert isinstance(engine.scan_connectors["openapi"], CodeHost)


@pytest.mark.parametrize("build", ["build_pg_engine", "build_duckdb_engine"])
def test_postgres_scanner_wins_on_duckdb_and_postgres(native_is_also_code, build):
    engine = getattr(engine_module, build)()
    assert "postgresql" not in engine.code_host_types
    assert not isinstance(engine.connector_for_source(_source("postgresql")), CodeHost)


def test_discover_keeps_the_native_connector(native_is_also_code):
    """Probing keeps the rule: of the connectors found available, the native one wins."""
    engine = engine_module.build_trino_engine()

    async def _available(_fetch):
        return ProbeResult(True, "ok")

    for c in engine._candidates:
        c.probe = _available  # type: ignore[method-assign]
    asyncio.run(engine.discover(lambda _sql: None))
    assert "elasticsearch" not in engine.code_host_types
    assert isinstance(
        engine.connectors["elasticsearch"], trino_connectors.TrinoElasticsearchConnector
    )


def test_natives_win_drops_only_shadowed_code_hosts():
    from provisa.federation.codehost_connectors import natives_win

    es = trino_connectors.TrinoElasticsearchConnector()
    openapi_land = trino_connectors.TrinoOpenapiConnector()
    es_host = trino_connectors.TrinoCodeHostConnector("elasticsearch")
    openapi_host = trino_connectors.TrinoCodeHostConnector("openapi")
    kept = natives_win([es_host, es, openapi_land, openapi_host])
    assert kept == [es, openapi_land, openapi_host]


@pytest.mark.parametrize("build", ["build_trino_engine", "build_pg_engine", "build_duckdb_engine"])
def test_trino_source_is_attached_through_the_code_host(build):
    """No engine reads a remote Trino in place with a connector of its own, so each attaches a
    Trino source through its built-in code source."""
    engine = getattr(engine_module, build)()
    assert "trino" in engine.code_host_types
    assert isinstance(engine.connector_for_source(_source("trino")), CodeHost)


def _neo4j(reach: str | None) -> SimpleNamespace:
    source = _source("neo4j")
    source.federation_hints = {} if reach is None else {"reach": reach}
    return source


@pytest.mark.parametrize("build", ["build_trino_engine", "build_pg_engine", "build_duckdb_engine"])
def test_a_neo4j_source_asking_to_be_read_live_is_attached_through_its_code(build):
    """REQ-2491 (4): no engine reads Neo4j in place with a connector of its own, so a source that
    asks to be read live (``reach: scan``) is attached through its built-in code source."""
    engine = getattr(engine_module, build)()
    assert "neo4j" in engine.code_host_types
    assert isinstance(engine.connector_for_source(_neo4j("scan")), CodeHost)


@pytest.mark.parametrize("build", ["build_trino_engine", "build_pg_engine", "build_duckdb_engine"])
def test_a_neo4j_source_left_as_it_is_is_a_refreshed_copy(build):
    """REQ-2491 (4): a refreshed copy stays the default, read by the API caller and landed."""
    engine = getattr(engine_module, build)()
    assert not isinstance(engine.connector_for_source(_neo4j(None)), CodeHost)
    assert not engine.asks_in_place(_neo4j(None))
    assert engine.asks_in_place(_neo4j("scan"))


@pytest.mark.parametrize("build", ["build_trino_engine", "build_pg_engine", "build_duckdb_engine"])
def test_neo4j_is_no_type_the_engine_reads_live_by_default(build):
    """REQ-2491 (4): its code host is one source's opt-in reach, not the type's: the type is
    landed (its copy), never listed among the types every source of which is read live."""
    from provisa.federation.engine import _code_host_reach

    live, dev_only, _ = _code_host_reach(getattr(engine_module, build)())
    assert "neo4j" not in live and "neo4j" not in dev_only


def test_a_native_neo4j_connector_would_win_over_the_code_host(monkeypatch):
    """REQ-2486 (amended 2026-12-26): were an engine to read Neo4j in place with a connector of
    its own, the code host the code host types add for it would be dropped and the native one
    would be the type's reach."""
    native = trino_connectors.TrinoElasticsearchConnector()
    native.source_type = "neo4j"  # type: ignore[misc]
    original = trino_connectors.build_trino_connectors

    def with_native():
        built = [c for c in original() if c.source_type != "neo4j"]
        built.append(trino_connectors.TrinoCodeHostConnector("neo4j"))
        built.append(native)
        from provisa.federation.codehost_connectors import natives_win

        return natives_win(built)

    monkeypatch.setattr(trino_connectors, "build_trino_connectors", with_native)
    engine = engine_module.build_trino_engine()
    assert "neo4j" not in engine.code_host_types
    assert engine.connector_for("neo4j") is native
    assert engine.connector_for_source(_neo4j(None)) is native
