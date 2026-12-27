# Copyright (c) 2026 Kenneth Stott
# Canary: 0c4b7e92-9d1a-4f63-b5e8-2a6d3f8c1e47
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""E2E: a large MongoDB collection on the pg engine is read live, never copied (REQ-1915 as
amended for MongoDB on PostgreSQL by REQ-2489).

The pg engine reads MongoDB live through its built-in code source, so a MongoDB table keeps no
row-by-row replica: ``row_materialize`` on it is refused by name at the save, and every read is
one find on the collection with the read's filter pushed down. An unfiltered read never copies
the collection into the worker (a 20M-document collection once held the request open): it is
answered at once, MongoDB sending only the documents the limit keeps. A read that binds the key,
by its own filter or through a join, fetches exactly those documents, and nothing is kept.

Everything here is the ``test`` instance: an engine and a PostgreSQL source this module starts
on this host (the engine's FDWs reach the code source beside the server), a MongoDB it starts on
a leased port, and an isolated server with its own control plane; all removed afterwards."""

# Requirements: REQ-1915, REQ-1865, REQ-2489

from __future__ import annotations

import os
import subprocess
import time

import httpx
import pytest
import yaml

pytestmark = [pytest.mark.integration]

_ROLE = "org_admin"
_HEADERS = {"X-Provisa-Role": _ROLE}
_DB = "rl"
_TABLE = "rl_order_docs"
_DOCS = [{"order_id": i, "status": "open" if i % 2 else "closed"} for i in range(1, 41)]
_PARENT = "rl_orders"


class _Mongo:
    """A MongoDB on a leased loopback port, profiling every operation (level 2)."""

    def __init__(self) -> None:
        from provisa.core.port_lease import lease_ports

        (self.port,) = lease_ports(1)
        self._name = f"provisa-itest-rlkey-mongo-{os.getpid()}"

    def client(self):
        import pymongo

        return pymongo.MongoClient(
            "127.0.0.1", self.port, directConnection=True, serverSelectionTimeoutMS=120_000
        )

    def start(self) -> None:
        from pymongo.errors import PyMongoError

        subprocess.run(
            ["docker", "run", "-d", "--rm", "--memory", "512m", "--name", self._name]
            + ["-p", f"127.0.0.1:{self.port}:27017", "mongo:7", "--profile", "2"],
            check=True,
            capture_output=True,
        )
        deadline = time.monotonic() + 120
        with self.client() as client:
            while True:
                try:
                    client.admin.command("ping")
                    break
                except PyMongoError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(1)
            client[_DB][_TABLE].insert_many([dict(d) for d in _DOCS])

    def profiled(self) -> int:
        """How many operations the profiler has recorded on the database so far."""
        with self.client() as client:
            return client[_DB]["system.profile"].count_documents({})

    def finds(self, before: int) -> list[dict]:
        """The finds served on the collection after the profiler's first ``before`` records:
        each its command and the documents it returned (``nreturned``), a getMore's under the
        find it continues."""
        with self.client() as client:
            profiled = client[_DB]["system.profile"].find({}).sort("$natural", 1).skip(before)
            return [
                {**p["command"], "op": p["op"], "nreturned": p["nreturned"]}
                for p in profiled
                if p["ns"] == f"{_DB}.{_TABLE}" and p["op"] in ("query", "getmore")
            ]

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


def _config(mongo: _Mongo, source) -> dict:
    from tests.embedded_pg import DATABASE, PASSWORD, ROLE

    return {
        "federation_engine": "pg",
        "auth": {
            "provider": "none",
            "assignments_source": "provisa",
            "default_assignments": [{"domain_id": "*", "role_id": _ROLE}],
        },
        "naming": {"domain_prefix": False, "rules": []},
        "cache": {"enabled": False},
        "domains": [{"id": "docs", "description": "row-level key e2e"}],
        # org_admin is the reserved administrative role (REQ-1349): every org has it and a
        # config file may not declare it.
        "roles": [],
        "sources": [
            {
                "id": "rl-mongo",
                "type": "mongodb",
                "host": "127.0.0.1",
                "port": mongo.port,
                "database": _DB,
                "federation_hints": {"direct_connection": "true"},
            },
            {
                "id": "rl-pg",
                "type": "postgresql",
                "host": "127.0.0.1",
                "port": source.port,
                "database": DATABASE,
                "username": ROLE,
                "password": PASSWORD,
            },
        ],
        "relationships": [
            {
                "id": "rl-orders-docs",
                "alias": "HAS_DOC",
                "cardinality": "one-to-one",
                "source_table_id": _PARENT,
                "source_column": "order_id",
                "target_table_id": _TABLE,
                "target_column": "order_id",
            }
        ],
        "tables": [
            {
                "source_id": "rl-pg",
                "domain_id": "docs",
                "schema": "public",
                "table": _PARENT,
                "columns": [
                    {
                        "name": "order_id",
                        "data_type": "integer",
                        "is_primary_key": True,
                        "visible_to": [_ROLE],
                    },
                    {"name": "amount", "data_type": "integer", "visible_to": [_ROLE]},
                ],
            },
            {
                # No row_materialize: on this engine it is refused (see the last test). No
                # landing TTL: a code table with one lands (REQ-2267), this one is read live.
                "source_id": "rl-mongo",
                "domain_id": "docs",
                "schema": _DB,
                "table": _TABLE,
                "columns": [
                    {
                        "name": "order_id",
                        "data_type": "integer",
                        "is_primary_key": True,
                        "visible_to": [_ROLE],
                    },
                    {"name": "status", "data_type": "varchar", "visible_to": [_ROLE]},
                ],
            },
        ],
    }


class _Stores:
    """The engine's store and the PostgreSQL source, both on this host."""

    def __init__(self, engine, source) -> None:
        self.engine = engine
        self.source = source

    def base_tables_named_like_the_collection(self) -> list[tuple[str, str]]:
        """Every ordinary table in the engine's store whose name holds the collection's: a
        replica would be one. The live attach's foreign table is not an ordinary table."""
        import psycopg

        with psycopg.connect(self.engine.dsn(), autocommit=True) as conn:
            return conn.execute(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE table_type = 'BASE TABLE' AND table_name LIKE %s",
                (f"%{_TABLE}%",),
            ).fetchall()


@pytest.fixture(scope="module")
def stores():
    import psycopg

    from tests.embedded_pg import start_local_postgres

    source = start_local_postgres()
    engine = start_local_postgres(fdws=True)
    try:
        with psycopg.connect(source.dsn(), autocommit=True) as conn:
            conn.execute(f"CREATE TABLE {_PARENT} (order_id integer PRIMARY KEY, amount integer)")
            # 500 has no document: its nested field is null and its row stands.
            conn.execute(f"INSERT INTO {_PARENT} VALUES (5, 50), (6, 60), (7, 70), (500, 1)")
        yield _Stores(engine, source)
    finally:
        for pg in (source, engine):
            pg.stop()


@pytest.fixture(scope="module")
def server(mongo, stores, tmp_path_factory):
    from tests.integration.isolated_server import IsolatedServer

    path = tmp_path_factory.mktemp("row_level_mongo") / "config.yaml"
    path.write_text(yaml.safe_dump(_config(mongo, stores.source)))
    srv = IsolatedServer(
        "row_level_key_mongo_e2e",
        engine="pg",
        config=str(path),
        control_plane="own",
        # The engine runs on this host, beside the server's code source.
        env={
            "PROVISA_MATERIALIZE_URL": stores.engine.dsn(),
            "PROVISA_ENGINE_URL": stores.engine.dsn(),
        },
    )
    srv.start(timeout=300)
    try:
        yield srv
    finally:
        srv.stop_process()


def _sql(server, sql: str) -> list[dict]:
    resp = httpx.post(
        f"{server.base_url}/data/sql",
        json={"sql": sql},
        headers=_HEADERS,
        timeout=server.request_timeout + 30,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["sql"]


def _returned(finds: list[dict]) -> int:
    return sum(f["nreturned"] for f in finds)


def test_an_unfiltered_read_is_answered_live_and_the_collection_is_not_read_whole(
    mongo, stores, server
):
    """REQ-1915 refused this read on a row-by-row replica; read live, it is answered, and the
    collection is still never copied: MongoDB sends only the one document the limit keeps."""
    before = mongo.profiled()
    started = time.monotonic()
    rows = _sql(server, f"SELECT order_id FROM {_TABLE} LIMIT 1")
    assert len(rows) == 1, rows
    assert rows[0]["order_id"] in {d["order_id"] for d in _DOCS}, rows
    assert time.monotonic() - started < 10  # one find, not a copy of the collection
    finds = mongo.finds(before)
    assert finds, "the read reached MongoDB"
    assert [f.get("limit") for f in finds if f["op"] == "query"] == [1], finds
    assert _returned(finds) == 1, finds
    assert stores.base_tables_named_like_the_collection() == []


def test_a_keyed_read_fetches_exactly_its_documents(mongo, stores, server):
    before = mongo.profiled()
    assert _sql(
        server, f"SELECT order_id, status FROM {_TABLE} WHERE order_id IN (3, 4) ORDER BY 1"
    ) == [
        {"order_id": 3, "status": "open"},
        {"order_id": 4, "status": "closed"},
    ]
    finds = mongo.finds(before)
    queries = [f for f in finds if f["op"] == "query"]
    # The key, pushed down to MongoDB as the find's filter.
    assert [f.get("filter") for f in queries] == [{"order_id": {"$in": [3, 4]}}], finds
    assert _returned(finds) == 2, finds  # its documents, not the collection
    # Nothing is kept: no replica holds the keys asked for, or the collection.
    assert stores.base_tables_named_like_the_collection() == []


def test_a_nested_graphql_field_fetches_exactly_its_documents(mongo, stores, server):
    """The bench's federated_join shape: the join supplies the key, so GraphQL answers what SQL
    does, and MongoDB sends the documents of the keys the parent rows ask for, not the
    collection."""
    before = mongo.profiled()
    resp = httpx.post(
        f"{server.base_url}/data/graphql",
        json={
            "query": "{ rlOrders(where: {orderId: {gte: 5, lte: 500}}, order_by: [{orderId: asc}])"
            " { orderId rlOrderDoc { status } } }"
        },
        headers=_HEADERS,
        timeout=server.request_timeout + 30,
    )
    assert resp.status_code == 200, resp.text
    assert "errors" not in resp.json(), resp.text
    assert resp.json()["data"]["rlOrders"] == [
        {"orderId": 5, "rlOrderDoc": {"status": "open"}},
        {"orderId": 6, "rlOrderDoc": {"status": "closed"}},
        {"orderId": 7, "rlOrderDoc": {"status": "open"}},
        {"orderId": 500, "rlOrderDoc": None},
    ]
    finds = mongo.finds(before)
    assert finds, "the read reached MongoDB"
    assert _returned(finds) == 3, finds  # 5, 6 and 7; 500 has no document
    assert stores.base_tables_named_like_the_collection() == []


def test_row_materialize_on_the_collection_is_refused_by_name(server):
    mutation = (
        f'mutation {{ registerTable(input: {{ sourceId: "rl-mongo", domainId: "docs", '
        f'schemaName: "{_DB}", tableName: "{_TABLE}", rowMaterialize: true, cacheTtl: 300, '
        f'columns: [{{ name: "order_id", dataType: "integer", visibleTo: ["{_ROLE}"], '
        f"isPrimaryKey: true }}, "
        f'{{ name: "status", dataType: "varchar", visibleTo: ["{_ROLE}"] }}] }}) {{ success message code }} }}'
    )
    resp = httpx.post(
        f"{server.base_url}/admin/graphql", json={"query": mutation}, headers=_HEADERS, timeout=60
    )
    assert resp.status_code == 200, resp.text
    assert "errors" not in resp.json(), resp.text
    refused = resp.json()["data"]["registerTable"]
    assert refused["success"] is False, refused
    assert refused["code"] == "schema.row_materialize_attached", refused
    assert _TABLE in refused["message"] and "rl-mongo" in refused["message"], refused
