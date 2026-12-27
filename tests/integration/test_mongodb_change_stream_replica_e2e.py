# Copyright (c) 2026 Kenneth Stott
# Canary: 33b219b0-fd97-4d0e-8c71-84d76e211a14
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.

"""E2E: MongoDB change streams on the pg engine (REQ-1861, as REQ-2489 and REQ-2267 make it).

The pg engine reaches MongoDB through its built-in code source, which it attaches. A code table
is read live unless it declares a landing TTL above 0 (REQ-2267, REQ-1907: one rule for every
code source), so each table here has a change signal of ``native`` and:

- with no landing TTL, it is read live: an insert, an update and a delete made in MongoDB are
  each in the very next read, and its change stream lands no copy in the engine's store;
- with a TTL of an hour, it is landed, and its replica is not rebuilt on the TTL: the change
  stream says it changed. Each change reaches a read within seconds, so nothing but the change
  stream can have asked for the rebuild.

Everything here is the ``test`` instance: an engine this module starts on this host (its FDWs
reach the code source beside the server), a single-node MongoDB replica set (change streams need
one) on a leased port, and an isolated server with its own control plane; all removed
afterwards."""

# Requirements: REQ-1861, REQ-2489, REQ-2267

from __future__ import annotations

import os
import subprocess
import time

import httpx
import pytest
import yaml

pytestmark = [pytest.mark.integration]

_ROLE = "org_admin"
#: Landed (a TTL of an hour), its replica refreshed by its change stream.
_LANDED = "cs_orders"
#: Read live (no landing TTL).
_LIVE = "cs_live_orders"
_DOCS = [{"order_id": 1, "status": "open"}, {"order_id": 2, "status": "closed"}]
# How long a change may take to reach a read of the landed table: the listener's debounce, one
# build, one swap.
_WITHIN_SECONDS = 60
# How long a change stream's build would take to land a copy of the live table: the listener's
# debounce (at most its 5 s max delay), one build, one swap.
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
                    for table in (_LANDED, _LIVE):
                        client["cs"][table].delete_many({})
                        client["cs"][table].insert_many([dict(d) for d in _DOCS])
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


def _table(name: str, **settings) -> dict:
    return {
        "source_id": "cs-mongo",
        "domain_id": "docs",
        "schema": "cs",
        "table": name,
        "change_signal": "native",
        **settings,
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
            # The change feed is what refreshes it; no TTL rebuild can within this test.
            _table(_LANDED, cache_ttl=3600),
            _table(_LIVE),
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


def _rows(server, table: str) -> list[dict]:
    resp = httpx.post(
        f"{server.base_url}/data/sql",
        json={"sql": f"SELECT order_id, status FROM {table} ORDER BY 1"},
        headers={"X-Provisa-Role": _ROLE},
        timeout=server.request_timeout + 30,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["sql"]


def _eventually(server, expected: list[dict]) -> float:
    """Seconds until a read of the landed table through Provisa returns ``expected``; fails after
    the bound with what the last read returned."""
    started = time.monotonic()
    seen: list[dict] = []
    while time.monotonic() - started < _WITHIN_SECONDS:
        seen = _rows(server, _LANDED)
        if seen == expected:
            return time.monotonic() - started
        time.sleep(1)
    raise AssertionError(f"after {_WITHIN_SECONDS}s the read still returns {seen}")


def _copies(engine, table: str) -> list[tuple[str, str]]:
    """Every ordinary table in the engine's store whose name holds ``table``'s: a replica would be
    one. The live attach's foreign table is not an ordinary table."""
    import psycopg

    with psycopg.connect(engine.dsn(), autocommit=True) as conn:
        return conn.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' AND table_name LIKE %s",
            (f"%{table}%",),
        ).fetchall()


def test_each_change_in_mongodb_reaches_the_replica_without_a_ttl(mongo, engine, server):
    assert _eventually(server, _DOCS) < _WITHIN_SECONDS  # the first build
    # Its landing TTL lands it: its replica is in the engine's store.
    assert _copies(engine, _LANDED) != []

    with mongo.client() as client:
        client["cs"][_LANDED].insert_one({"order_id": 3, "status": "open"})
    _eventually(server, [*_DOCS, {"order_id": 3, "status": "open"}])

    with mongo.client() as client:
        client["cs"][_LANDED].update_one({"order_id": 1}, {"$set": {"status": "shipped"}})
    _eventually(
        server,
        [
            {"order_id": 1, "status": "shipped"},
            {"order_id": 2, "status": "closed"},
            {"order_id": 3, "status": "open"},
        ],
    )

    with mongo.client() as client:
        client["cs"][_LANDED].delete_one({"order_id": 2})
    _eventually(server, [{"order_id": 1, "status": "shipped"}, {"order_id": 3, "status": "open"}])


def test_each_change_in_mongodb_reaches_the_very_next_live_read_with_no_replica(
    mongo, engine, server
):
    assert _rows(server, _LIVE) == _DOCS  # the first read, live: no build to wait for

    with mongo.client() as client:
        client["cs"][_LIVE].insert_one({"order_id": 3, "status": "open"})
    assert _rows(server, _LIVE) == [*_DOCS, {"order_id": 3, "status": "open"}]

    with mongo.client() as client:
        client["cs"][_LIVE].update_one({"order_id": 1}, {"$set": {"status": "shipped"}})
    assert _rows(server, _LIVE) == [
        {"order_id": 1, "status": "shipped"},
        {"order_id": 2, "status": "closed"},
        {"order_id": 3, "status": "open"},
    ]

    with mongo.client() as client:
        client["cs"][_LIVE].delete_one({"order_id": 2})
    assert _rows(server, _LIVE) == [
        {"order_id": 1, "status": "shipped"},
        {"order_id": 3, "status": "open"},
    ]

    # Its change stream keeps no copy of the collection in the engine's store, before or after
    # the window in which a build it asked for would have landed one.
    deadline = time.monotonic() + _BUILD_WINDOW_SECONDS
    while time.monotonic() < deadline:
        assert _copies(engine, _LIVE) == []
        time.sleep(1)
