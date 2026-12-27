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


def test_trino_reads_prometheus_with_its_own_connector():
    """REQ-2491: Prometheus is a built-in code source, and Trino keeps its prometheus connector
    (REQ-2486 amendment 2026-12-26): its code host is dropped there, with nothing patched."""
    connectors = trino_connectors.build_trino_connectors()
    reaches = [c for c in connectors if c.source_type == "prometheus"]
    assert [type(c) for c in reaches] == [trino_connectors.TrinoPrometheusConnector]
    engine = engine_module.build_trino_engine()
    assert "prometheus" not in engine.code_host_types
    assert engine.reads_natively("prometheus")
    chosen = engine.connector_for_source(_source("prometheus"))
    assert isinstance(chosen, trino_connectors.TrinoPrometheusConnector)


@pytest.mark.parametrize("build", ["build_pg_engine", "build_duckdb_engine"])
def test_an_engine_with_no_prometheus_connector_attaches_its_code_host(build):
    """REQ-2491: DuckDB and the PostgreSQL engine have no Prometheus connector of their own, so
    a Prometheus source is attached through its built-in code source there."""
    engine = getattr(engine_module, build)()
    assert "prometheus" in engine.code_host_types
    assert not engine.reads_natively("prometheus")
    assert isinstance(engine.connector_for_source(_source("prometheus")), CodeHost)


# -- REQ-2491: Druid, a built-in type Trino reads with its own connector ---------------------------


def test_trino_reads_druid_with_its_own_connector():
    """No patching: Druid is a built-in code type, and Trino keeps its Druid connector."""
    assert "druid" in ATTACHED_CODE_TYPES
    engine = engine_module.build_trino_engine()
    assert "druid" not in engine.code_host_types
    assert engine.reads_natively("druid")
    chosen = engine.connector_for_source(_source("druid"))
    assert isinstance(chosen, trino_connectors.TrinoDruidConnector)
    reaches = [c for c in trino_connectors.build_trino_connectors() if c.source_type == "druid"]
    assert [type(c) for c in reaches] == [trino_connectors.TrinoDruidConnector]


@pytest.mark.parametrize("build", ["build_pg_engine", "build_duckdb_engine"])
def test_druid_is_attached_through_the_code_host_elsewhere(build):
    """An engine with no Druid connector of its own reads it through its built-in code source."""
    engine = getattr(engine_module, build)()
    assert "druid" in engine.code_host_types
    assert not engine.reads_natively("druid")
    assert isinstance(engine.connector_for_source(_source("druid")), CodeHost)
