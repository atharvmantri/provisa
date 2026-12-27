# Copyright (c) 2026 Kenneth Stott
# Canary: 2c9f6b18-4e73-4d0a-9b5e-7a1d3c8e0f62
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Integration: a Druid source read live through its built-in Rust code source (REQ-2491).

The ``test`` instance: an isolated server on the DuckDB engine, which has no Druid connector of
its own, beside the stack's Druid broker holding the widgets datasource
(test_druid_source_e2e._seed_druid). The broker is the test's own (the stack starts Druid for each
test and removes it after), so one test reads it every way. A role reads the widgets:

- a filtered read answers the rows the filter keeps, read from the broker;
- an order by a column other than ``__time``, which a Druid scan does not sort by, with a limit,
  answers as the statement asks: the order and the limit are applied to what the broker answered;
- every row answers as the broker holds it, the same as the Python client reads it."""

# Requirements: REQ-2491

from __future__ import annotations

import os

import httpx
import pytest
import yaml

from tests.integration.test_druid_source_e2e import _DATASOURCE, _WIDGETS, _seed_druid

pytestmark = [pytest.mark.integration, pytest.mark.requires_druid]

_ROLE = "org_admin"
_HOST = os.environ.get("DRUID_HOST", "localhost")
_PORT = int(os.environ.get("DRUID_BROKER_PORT", "8082"))


def _config() -> dict:
    return {
        "federation_engine": "duckdb",
        "auth": {
            "provider": "none",
            "assignments_source": "provisa",
            "default_assignments": [{"domain_id": "*", "role_id": _ROLE}],
        },
        "naming": {"domain_prefix": False, "rules": []},
        "cache": {"enabled": False},
        "domains": [{"id": "shop", "description": "Shop"}],
        "roles": [],
        "sources": [
            {
                "id": "remote_druid",
                "type": "druid",
                "host": _HOST,
                "port": _PORT,
                # Read on every query: no landing TTL (REQ-2267's attach rule).
                "cache_ttl": 0,
            }
        ],
        "tables": [
            {
                "source_id": "remote_druid",
                "domain_id": "shop",
                "schema": "druid",
                "table": _DATASOURCE,
                "columns": [
                    {"name": "id", "data_type": "varchar", "visible_to": [_ROLE]},
                    {"name": "name", "data_type": "varchar", "visible_to": [_ROLE]},
                ],
            }
        ],
    }


@pytest.fixture
def server(_heavy_db_service, tmp_path):
    """The isolated server, started once this test's Druid holds the widgets."""
    from tests.integration.isolated_server import IsolatedServer

    _seed_druid()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_config()))
    srv = IsolatedServer(
        "druid_source_live", engine="duckdb", config=str(path), control_plane="own"
    )
    srv.start(timeout=300)
    try:
        yield srv
    finally:
        srv.stop_process()


def _sql(srv, sql: str) -> list[dict]:
    response = httpx.post(
        f"{srv.base_url}/data/sql",
        json={"sql": sql},
        headers={"X-Provisa-Role": _ROLE},
        timeout=srv.request_timeout + 120,
    )
    assert response.status_code == 200, response.text
    return response.json()["data"]["sql"]


def test_druid_is_read_live_through_its_code_source(server):
    from provisa.druid.fetch import DruidConnection, fetch_rows

    # A filtered read answers the rows the filter keeps.
    rows = _sql(server, f"SELECT id, name FROM {_DATASOURCE} WHERE name = 'Widget B'")
    assert rows == [{"id": "2", "name": "Widget B"}]
    # An order a Druid scan does not sort by, with a limit, answers as the statement asks.
    rows = _sql(server, f"SELECT id FROM {_DATASOURCE} ORDER BY id DESC LIMIT 2")
    assert rows == [{"id": "3"}, {"id": "2"}]
    # Every row answers as the Python client reads it.
    python = fetch_rows(DruidConnection.build(_HOST, _PORT), _DATASOURCE, ["id", "name"])
    rows = _sql(server, f"SELECT id, name FROM {_DATASOURCE} ORDER BY id")
    assert rows == sorted(python, key=lambda r: r["id"])
    assert [(r["id"], r["name"]) for r in rows] == _WIDGETS
