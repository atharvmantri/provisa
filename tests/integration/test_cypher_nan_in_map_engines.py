# Copyright (c) 2026 Kenneth Stott
# Canary: 3b8e1f52-7c4a-4d9e-a06b-5e2d9c1f7a83
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Integration: a NaN or an infinity inside a map or a list the engine builds as JSON answers
alike on the pg engine, Trino and DuckDB (REQ-778).

DuckDB wrote such a float as a bare NaN, which the answer reads as the float it is; PostgreSQL and
Trino wrote the text "NaN", which read as a string. Cypher over HTTP and the Neo4j Query API refuse
a returned value holding one with 400, naming it, and refuse nothing when the value is not
returned (``WITH {a: n.x, b: 1} AS m RETURN m.b``). Bolt answers the float, as Neo4j does. A text
"NaN" is a text everywhere."""

# Requirements: REQ-778

from __future__ import annotations

import math

import httpx
import pytest
import pytest_asyncio

from tests.integration.test_cypher_range_engines import _ROLE, _pg_config

pytestmark = [pytest.mark.integration]


def _pg_server(org: str, tmp_path_factory):
    """The pg engine on a PostgreSQL of the test's own, beside a source PostgreSQL, Bolt on."""
    import psycopg
    import yaml

    from tests.embedded_pg import start_local_postgres
    from tests.integration.isolated_server import IsolatedServer

    source = start_local_postgres()
    store = start_local_postgres(fdws=True)
    with psycopg.connect(source.dsn(), autocommit=True) as conn:
        conn.execute("CREATE TABLE orders (id integer PRIMARY KEY, region text)")
        conn.execute("INSERT INTO orders VALUES (1, 'east'), (2, 'west')")
    path = tmp_path_factory.mktemp("cypher_nan_pg") / "config.yaml"
    path.write_text(yaml.safe_dump(_pg_config(source)))
    srv = IsolatedServer(
        org,
        engine="pg",
        config=str(path),
        control_plane="own",
        enable_bolt=True,
        env={"PROVISA_MATERIALIZE_URL": store.dsn(), "PROVISA_ENGINE_URL": store.dsn()},
    )
    return srv, [source.stop, store.stop]


def _trino_server(org: str):
    from tests.integration.isolated_server import IsolatedServer

    srv = IsolatedServer(
        org,
        engine="trino",
        config="tests/fixtures/sample_config.yaml",
        control_plane="postgres",
        enable_bolt=True,
        env={"PROVISA_REDIRECT_ENABLED": "false"},
    )
    return srv, []


def _duckdb_server(org: str):
    import tempfile
    from pathlib import Path

    from tests.integration.isolated_server import IsolatedServer

    store_dir = tempfile.TemporaryDirectory()
    srv = IsolatedServer(
        org,
        engine="duckdb",
        config="tests/fixtures/duckdb_sqlite_config.yaml",
        control_plane="own",
        enable_bolt=True,
        materialize_store_url=f"duckdb:///{Path(store_dir.name) / 'materialize.duckdb'}",
    )
    return srv, [store_dir.cleanup]


@pytest_asyncio.fixture(
    scope="module",
    params=[
        pytest.param("pg", id="pg", marks=pytest.mark.local_platform),
        pytest.param("trino", id="trino", marks=pytest.mark.requires_trino),
        pytest.param("duckdb", id="duckdb"),
    ],
)
async def server(request, tmp_path_factory):
    from tests.integration.isolated_server import drop_org_schema

    org = f"cypher_nan_map_{request.param}"
    if request.param == "pg":
        srv, cleanups = _pg_server(org, tmp_path_factory)
    elif request.param == "trino":
        srv, cleanups = _trino_server(org)
    else:
        srv, cleanups = _duckdb_server(org)
    try:
        srv.start()
        yield srv
    finally:
        srv.stop_process()
        if request.param == "trino":
            await drop_org_schema(org)
        for cleanup in cleanups:
            cleanup()


def _post(srv, path: str, body: dict) -> httpx.Response:
    return httpx.post(
        f"{srv.base_url}{path}",
        json=body,
        headers={"x-provisa-role": _ROLE},
        timeout=srv.request_timeout + 30,
    )


def _cypher(srv, statement: str) -> httpx.Response:
    return _post(srv, "/data/cypher", {"query": statement})


def _neo4j(srv, statement: str) -> httpx.Response:
    return _post(srv, "/db/neo4j/query/v2", {"statement": statement})


def _bolt(srv, statement: str) -> list[dict]:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(f"bolt://127.0.0.1:{srv.bolt_port}", auth=(_ROLE, ""))
    try:
        with driver.session() as session:
            return [record.data() for record in session.run(statement)]
    finally:
        driver.close()


#: A returned map or list holding a float JSON has no form for, and the value it holds.
_REFUSED = {
    "nan in a map": ("RETURN {a: 0.0 / 0, b: 1} AS m", "NaN"),
    "infinity in a map": ("RETURN {a: 1.0 / 0, b: 'x'} AS m", "Infinity"),
    "negative infinity in a map": ("RETURN {a: -1.0 / 0} AS m", "-Infinity"),
    "nan in a map in a map": ("RETURN {a: {b: 0.0 / 0}, c: 1} AS m", "NaN"),
    "infinity in a list in a map": ("RETURN {a: [1.5, 1.0 / 0]} AS m", "Infinity"),
    "nan in a list nested past its depth": ("RETURN [[[[[[[[[0.0 / 0]]]]]]]]] AS m", "NaN"),
    "nan in a map passed on": ("WITH {a: 0.0 / 0, b: 1} AS m RETURN m AS m", "NaN"),
}


@pytest.mark.parametrize("statement, value", _REFUSED.values(), ids=_REFUSED.keys())
def test_cypher_over_http_refuses_a_returned_value_holding_it(server, statement, value):
    resp = _cypher(server, statement)
    assert resp.status_code == 400, resp.text
    assert resp.json()["code"] == "cypher.non_finite_number", resp.text
    assert resp.json()["params"] == {"column": "m", "value": value}, resp.text


@pytest.mark.parametrize("statement, value", _REFUSED.values(), ids=_REFUSED.keys())
def test_the_neo4j_query_api_refuses_a_returned_value_holding_it(server, statement, value):
    resp = _neo4j(server, statement)
    assert resp.status_code == 400, resp.text
    (error,) = resp.json()["errors"]
    assert error["code"] == "Neo.ClientError.Statement.ArgumentError", resp.text
    assert error["message"].endswith(f"m is {value}"), resp.text


_NOT_RETURNED = "WITH {a: 0.0 / 0, b: 1} AS m RETURN m.b AS v"
_TEXTS = "RETURN {a: 'NaN', b: 'Infinity', c: '-Infinity'} AS m"


def test_a_value_not_returned_is_refused_by_neither_http_surface(server):
    resp = _cypher(server, _NOT_RETURNED)
    assert resp.status_code == 200, resp.text
    assert resp.json()["rows"] == [[1]] or resp.json()["rows"] == [{"v": 1}], resp.text
    resp = _neo4j(server, _NOT_RETURNED)
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["values"] == [[1]], resp.text


def test_a_text_that_reads_nan_is_a_text_on_each_surface(server):
    texts = {"a": "NaN", "b": "Infinity", "c": "-Infinity"}
    resp = _cypher(server, _TEXTS)
    assert resp.status_code == 200, resp.text
    (row,) = resp.json()["rows"]
    assert (row["m"] if isinstance(row, dict) else row[0]) == texts, resp.text
    resp = _neo4j(server, _TEXTS)
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["values"] == [[texts]], resp.text
    assert _bolt(server, _TEXTS) == [{"m": texts}]


def test_bolt_answers_the_float_as_neo4j_does(server):
    ((m,),) = [
        tuple(r.values())
        for r in _bolt(
            server,
            "RETURN {a: 0.0 / 0, b: 1, c: 1.0 / 0, d: -1.0 / 0, e: {f: 0.0 / 0}, "
            "g: [1.5, 0.0 / 0]} AS m",
        )
    ]
    assert isinstance(m["a"], float) and math.isnan(m["a"]), m
    assert m["b"] == 1, m
    assert m["c"] == math.inf and m["d"] == -math.inf, m
    assert isinstance(m["e"]["f"], float) and math.isnan(m["e"]["f"]), m
    assert m["g"][0] == 1.5 and isinstance(m["g"][1], float) and math.isnan(m["g"][1]), m
    assert _bolt(server, _NOT_RETURNED) == [{"v": 1}]
