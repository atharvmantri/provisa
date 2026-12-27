# Copyright (c) 2026 Kenneth Stott
# Canary: 33b219b0-fd97-4d0e-8c71-84d76e211a14
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.

"""E2E: every change in MongoDB reaches the very next read on the pg engine, with no replica
(REQ-1861 as amended for MongoDB on PostgreSQL by REQ-2489).

The pg engine reads MongoDB live through its built-in code source, so a MongoDB table keeps no
whole-table replica for its change stream to refresh. A table whose change signal is ``native``
is still accepted, and its cache TTL is an hour, so nothing but a live read can answer a change
at once: an insert, an update and a delete made in MongoDB are each in the very next read
through Provisa, and the engine's store never holds a copy of the collection.

Everything here is the ``test`` instance: an engine this module starts on this host (its FDWs
reach the code source beside the server), a single-node MongoDB replica set (the change signal
asks for one) on a leased port, and an isolated server with its own control plane; all removed
afterwards."""

# Requirements: REQ-1861, REQ-2489

from __future__ import annotations

import os
import subprocess
import time

import httpx
import pytest
import yaml

pytestmark = [pytest.mark.integration]

_ROLE = "org_admin"
_TABLE = "cs_orders"
_DOCS = [{"order_id": 1, "status": "open"}, {"order_id": 2, "status": "closed"}]
# How long a change stream's rebuild would take to land a copy: the listener's debounce (at most
# its 5 s max delay), one build, one swap.
_BUILD_WINDOW_SECONDS = 30


class _Mongo:
    """A single-node MongoDB replica set (the source) on a leased loopback port."""

    def __init__(self) -> None:
        from provisa.core.port_lease import lease_ports

        (self.port,) = lease_ports(1)
        self._name = f"provisa-itest-cs-mongo-{os.getpid()}"

    def start(self) -> None:
        import pymongo.errors

        subprocess.run(
            ["docker", "run", "-d", "--rm", "--memory", "512m", "--name", self._name]
            + ["-p", f"127.0.0.1:{self.port}:27017", "mongo:7"]
            + ["--replSet", "rs0", "--bind_ip_all"],
            check=True,
            capture_output=True,
        )
        with self.client() as client:
            client.admin.command("ping")
            # A single-node replica set: change streams are served only by one.
            client.admin.command("replSetInitiate")
            deadline = time.monotonic() + 120
            while True:
                try:
                    client["cs"][_TABLE].insert_many([dict(d) for d in _DOCS])
                    break
                except pymongo.errors.PyMongoError:  # no primary elected yet
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(1)

    def client(self):
        import pymongo

        return pymongo.MongoClient(
            "127.0.0.1", self.port, directConnection=True, serverSelectionTimeoutMS=120_000
        )

    def stop(self) -> None:
        subprocess.run(["docker", "rm", "-f", self._name], capture_output=True)


@pytest.fixture(scope="module")
def mongo():
    m = _Mongo()
    try:
        m.start()
        yield m
    finally:
        m.stop()


@pytest.fixture(scope="module")
def engine():
    from tests.embedded_pg import start_local_postgres

    pg = start_local_postgres(fdws=True)
    try:
        yield pg
    finally:
        pg.stop()


@pytest.fixture(scope="module")
def server(mongo, engine, tmp_path_factory):
    from tests.integration.isolated_server import IsolatedServer

    cfg = {
        "federation_engine": "pg",
        "auth": {
            "provider": "none",
            "assignments_source": "provisa",
            "default_assignments": [{"domain_id": "*", "role_id": _ROLE}],
        },
        "naming": {"domain_prefix": False, "rules": []},
        "cache": {"enabled": False},
        "domains": [{"id": "docs", "description": "change stream e2e"}],
        # org_admin is the reserved administrative role (REQ-1349): every org has it and a
        # config file may not declare it.
        "roles": [],
        "sources": [
            {
                "id": "cs-mongo",
                "type": "mongodb",
                "host": "127.0.0.1",
                "port": mongo.port,
                "database": "cs",
                "federation_hints": {"direct_connection": "true"},
            }
        ],
        "tables": [
            {
                "source_id": "cs-mongo",
                "domain_id": "docs",
                "schema": "cs",
                "table": _TABLE,
                # Accepted, but no TTL rebuild can answer a change within this test.
                "change_signal": "native",
                "cache_ttl": 3600,
                "columns": [
                    {
                        "name": "order_id",
                        "data_type": "integer",
                        "is_primary_key": True,
                        "visible_to": [_ROLE],
                    },
                    {"name": "status", "data_type": "varchar", "visible_to": [_ROLE]},
                ],
            }
        ],
    }
    path = tmp_path_factory.mktemp("change_stream_mongo") / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    srv = IsolatedServer(
        "mongodb_change_stream_e2e",
        engine="pg",
        config=str(path),
        control_plane="own",
        # The engine runs on this host, beside the server's code source.
        env={"PROVISA_MATERIALIZE_URL": engine.dsn(), "PROVISA_ENGINE_URL": engine.dsn()},
    )
    srv.start(timeout=300)
    try:
        yield srv
    finally:
        srv.stop_process()


def _rows(server) -> list[dict]:
    resp = httpx.post(
        f"{server.base_url}/data/sql",
        json={"sql": f"SELECT order_id, status FROM {_TABLE} ORDER BY 1"},
        headers={"X-Provisa-Role": _ROLE},
        timeout=server.request_timeout + 30,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["sql"]


def _copies(engine) -> list[tuple[str, str]]:
    """Every ordinary table in the engine's store whose name holds the collection's: a replica
    would be one. The live attach's foreign table is not an ordinary table."""
    import psycopg

    with psycopg.connect(engine.dsn(), autocommit=True) as conn:
        return conn.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' AND table_name LIKE %s",
            (f"%{_TABLE}%",),
        ).fetchall()


def test_each_change_in_mongodb_reaches_the_very_next_read_with_no_replica(mongo, engine, server):
    assert _rows(server) == _DOCS  # the first read, live: no build to wait for

    with mongo.client() as client:
        client["cs"][_TABLE].insert_one({"order_id": 3, "status": "open"})
    assert _rows(server) == [*_DOCS, {"order_id": 3, "status": "open"}]

    with mongo.client() as client:
        client["cs"][_TABLE].update_one({"order_id": 1}, {"$set": {"status": "shipped"}})
    assert _rows(server) == [
        {"order_id": 1, "status": "shipped"},
        {"order_id": 2, "status": "closed"},
        {"order_id": 3, "status": "open"},
    ]

    with mongo.client() as client:
        client["cs"][_TABLE].delete_one({"order_id": 2})
    assert _rows(server) == [
        {"order_id": 1, "status": "shipped"},
        {"order_id": 3, "status": "open"},
    ]

    # The change signal keeps no copy of the collection in the engine's store, before or after
    # the window in which its listener's rebuild would have landed one.
    deadline = time.monotonic() + _BUILD_WINDOW_SECONDS
    while time.monotonic() < deadline:
        assert _copies(engine) == []
        time.sleep(1)
