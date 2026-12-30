# Copyright (c) 2026 Kenneth Stott
# Canary: 8599089f-397c-47c6-9d98-c0176f76c5eb
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2404 (amended 2026-12-24, A READ ON ANY ENGINE IS KEPT): a ``POST /data/sql`` read that the
PostgreSQL or the DuckDB engine runs as one statement, and a GraphQL aggregate on the PostgreSQL
engine, are kept for the compiled HTTP adapter, and answered and recorded as Python does.

A server of its own on each engine. Each request is sent both ways: one with a ``baggage`` header
is always Python's (tests/unit/test_http_graphql_adapter.py)."""

# Requirements: REQ-2404, REQ-1224, REQ-1682

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import psutil
import psycopg
import pytest

from tests import source_login
from tests.embedded_pg import PASSWORD, ROLE
from tests.integration.worker_boot_harness import WorkerBoot, _config, kept_reads_settled
from tests.unit import test_http_graphql_adapter as graphql
from tests.unit.test_http_graphql_adapter import (
    _PYTHONS,
    Answer,
    Records,
    _connect,
    _query_log,
    _send,
    _set,
    _state,
    _until,
)
from tests.unit.test_http_sql_adapter import _ask, _never_kept, _sent, _stays_kept

_ROLES = ["org_admin", "analyst", "masked", "member"]
_ROWS = 20_000

_SETUP = f"""
CREATE TABLE public.trips (
    id integer PRIMARY KEY, meter bigint, picked_up timestamptz, seen timestamp, day date,
    at time, fare numeric(10, 2), distance double precision, ratio real, shared boolean,
    note text, code uuid, tags jsonb, zone_id integer);
INSERT INTO public.trips VALUES
    (1, 9007199254740993, '2024-01-01 00:00Z', '2024-01-01 00:00', '2024-01-01', '08:30', 10.50,
     1.25, 0.1, true, 'plain', '00000000-0000-0000-0000-000000000007',
     '{{"b": 1.50, "a": [1, null]}}', 1),
    (2, -1, '2024-07-01 12:30:45.123456Z', '2024-07-01 12:30:45.5', '1999-12-31', '23:59:59.5',
     0.00, 1e300, 1e30, false, 'é "q" \\ ' || chr(8232), NULL, '"text"', 2),
    (3, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    (4, 0, 'infinity', '-infinity', 'infinity', '00:00', -7.25, 'NaN', '-Infinity', true, '',
     NULL, 'null', 1);
CREATE TABLE public.zones (id integer PRIMARY KEY, name text);
INSERT INTO public.zones VALUES (1, 'north'), (2, 'south');
CREATE TABLE public.many (id integer PRIMARY KEY, label text, "of" integer);
INSERT INTO public.many SELECT i, 'label ' || i, 1 FROM generate_series(1, {_ROWS}) i;
CREATE TABLE public.live_trips AS SELECT id, note, fare, zone_id FROM public.trips;
CREATE TABLE public.live_zones AS SELECT * FROM public.zones;
"""
_TRIPS = {
    "id": "integer",
    "meter": "bigint",
    "picked_up": "timestamp with time zone",
    "seen": "timestamp",
    "day": "date",
    "at": "time",
    "fare": "decimal(10,2)",
    "distance": "double",
    "ratio": "real",
    "shared": "boolean",
    "note": "varchar",
    "code": "uuid",
    "tags": "jsonb",
    "zone_id": "integer",
}
_ZONES = {"id": "integer", "name": "varchar"}


def _table(source: str, name: str, columns: dict[str, str], *, copied: bool) -> dict[str, Any]:
    masks = [
        {"to": ["org_admin", "analyst", "member"], "mask": None},
        {"mask": {"type": "constant", "value": None}},
    ]
    return {
        "source_id": source,
        "domain_id": "sales",
        "schema": "public",
        "table": name,
        # REQ-236: rows held in memory are read in the table's place, by Python.
        "hot": False,
        "enable_aggregates": True,
        **({"replicate": 0, "cache_ttl": 86_400} if copied else {}),
        "columns": [
            {
                "name": column,
                "data_type": data_type,
                "visible_to": _ROLES,
                "is_primary_key": column == "id",
                **({"masks": masks} if column == "distance" else {}),
            }
            for column, data_type in columns.items()
        ],
    }


def _zone_of(trips: str, zones: str) -> dict[str, Any]:
    return {
        "id": f"{trips}-zone",
        "source_table_id": trips,
        "target_table_id": zones,
        "source_column": "zone_id",
        "target_column": "id",
        "cardinality": "many-to-one",
        "graphql_alias": "zone",
    }


def _role(name: str, **more: Any) -> dict[str, Any]:
    return {
        "id": name,
        "description": "Test role.",
        "capabilities": ["query_development"],
        "domain_access": ["*"],
        **more,
    }


@contextmanager
def _launched(postgres: Any, engine: str) -> Iterator[WorkerBoot]:
    database = f"provisa_kept_sql_on_{engine}"
    config = _config("127.0.0.1", postgres.port, database)
    sales = config["sources"][0]
    fares = {**sales, "id": "fares-pg", "gql_naming_convention": "hasura-default"}
    env = {"PROVISA_REDIRECT_ENABLED": "false", "PROVISA_SOURCE_INDEXES_MINUTES": "1440"}
    if engine == "pg":
        env["PROVISA_ENGINE_URL"] = env["PROVISA_MATERIALIZE_URL"] = postgres.dsn(database)
    boot = WorkerBoot(
        1,
        pg_host="127.0.0.1",
        pg_port=postgres.port,
        pg_user=ROLE,
        pg_password=PASSWORD,
        app="tests.kept_reads_main:app",
        database=database,
        engine=engine,
        extra_config={
            "federation_engine": engine,
            "server": {"config_reload_interval": 0.5},
            "sources": [sales, fares, {**fares, "id": "places-pg"}],
            "tables": [
                config["tables"][0],
                _table("fares-pg", "trips", _TRIPS, copied=True),
                _table(
                    "fares-pg",
                    "many",
                    {"id": "integer", "label": "varchar", "of": "integer"},
                    copied=True,
                ),
                _table("places-pg", "zones", _ZONES, copied=True),
                _table(
                    "fares-pg",
                    "live_trips",
                    {
                        "id": "integer",
                        "note": "varchar",
                        "fare": "decimal(10,2)",
                        "zone_id": "integer",
                    },
                    copied=False,
                ),
                _table("places-pg", "live_zones", _ZONES, copied=False),
            ],
            "relationships": [_zone_of("trips", "zones"), _zone_of("live_trips", "live_zones")],
            "roles": [_role("masked"), _role("member", session_vars={"zone": "1"})],
            "rls_rules": [
                *(
                    {
                        "description": "Test rule.",
                        "table_id": table,
                        "role_id": "masked",
                        "filter": "id <> 2",
                    }
                    for table in ("trips", "live_trips")
                ),
                {
                    "description": "Test rule.",
                    "table_id": "trips",
                    "role_id": "member",
                    "filter": "zone_id = CAST(current_setting('provisa.zone') AS INTEGER)",
                },
            ],
        },
        env=env,
    )
    boot.create_database()
    with psycopg.connect(postgres.dsn(database), autocommit=True) as conn:
        conn.execute(_SETUP.encode())
        for statement in source_login.grant_statements("public"):
            conn.execute(statement)
    try:
        boot.start()
        boot.wait_all_ready(timeout=300)
        kept_reads_settled(boot)
        yield boot
    finally:
        print(boot.log_text()[-6000:])
        boot.cleanup()
        boot.drop_database()


@pytest.fixture(scope="module")
def postgres(embedded_postgres_fdw):
    with psycopg.connect(embedded_postgres_fdw.dsn(), autocommit=True) as conn:
        for statement in source_login.create_statements("provisa"):
            conn.execute(statement)
        yield embedded_postgres_fdw
        conn.execute(f"DROP OWNED BY {source_login.USER}".encode())
        conn.execute(f"DROP ROLE {source_login.USER}".encode())


@pytest.fixture(scope="module", params=["pg", "duckdb"])
def on(request, postgres):
    """A server on each engine, and the records it writes."""
    with _launched(postgres, request.param) as boot:
        yield SimpleNamespace(engine=request.param, boot=boot, records=Records(boot))


_ALL = ", ".join(_TRIPS)
READS: dict[str, tuple[str, list[Any] | None]] = {
    "every kind of value": (f"SELECT {_ALL} FROM sales.trips ORDER BY id", None),
    "no row": ("SELECT id, fare FROM sales.trips WHERE id = 99", None),
    "a bound number": ("SELECT id, note FROM sales.trips WHERE id > $1 ORDER BY id", [1]),
    "bound text": ("SELECT id, note FROM sales.trips WHERE note = $1", ["plain"]),
    "a limit": ("SELECT id, fare FROM sales.trips ORDER BY id LIMIT 2", None),
    "a join of two sources": (
        "SELECT t.id, t.fare, z.name FROM sales.trips t JOIN sales.zones z "
        "ON t.zone_id = z.id ORDER BY t.id",
        None,
    ),
    "a join read at its sources": (
        "SELECT t.id, t.note, z.name FROM sales.live_trips t JOIN sales.live_zones z "
        "ON t.zone_id = z.id ORDER BY t.id",
        None,
    ),
    "an aggregate": (
        "SELECT count(*) AS n, sum(fare) AS total, sum(meter) AS meters, avg(fare) AS mean, "
        "max(day) AS latest FROM sales.trips WHERE id <= $1",
        [3],
    ),
    "groups": (
        "SELECT zone_id, count(*) AS n, min(note) AS first FROM sales.trips "
        "GROUP BY zone_id ORDER BY zone_id",
        None,
    ),
}


def _is_pythons_own(on: Any, ask: Any, *asked: Any, records: int, logged: bool, **how: Any) -> Any:
    """The adapter's answer to one more request, which is Python's to the byte and leaves the
    records Python's own leaves."""
    pythons = ask(on.boot, *asked, **how, **_PYTHONS)
    assert pythons.status == 200, pythons
    _stays_kept(on.boot, *asked, ask=ask, **how)
    on.records.settled()
    served = _state(on.boot)["served"]
    assert ask(on.boot, *asked, **how) == pythons
    assert _state(on.boot)["served"] == served + 1
    if logged:
        kept = on.records.take(records)
        ask(on.boot, *asked, **how, **_PYTHONS)
        assert kept == on.records.take(records)
    else:
        ask(on.boot, *asked, **how, **_PYTHONS)
        assert on.records.rest() == []
    return pythons


@pytest.mark.parametrize("logged", [True, False], ids=["audited", "not audited"])
@pytest.mark.parametrize("name", READS)
@pytest.mark.parametrize("role", ["analyst", "masked"])
def test_a_kept_sql_read_is_answered_and_recorded_as_python_does(on, name, role, logged):
    """The masked role's row rule and mask hold in the kept statement, as in Python's."""
    sql, params = READS[name]
    _query_log(on.boot, logged)
    answer = _is_pythons_own(on, _ask, sql, params, role=role, records=1, logged=logged)
    if name == "every kind of value":
        rows = json.loads(answer.body)["data"]["sql"]
        assert [row["id"] for row in rows] == ([1, 3, 4] if role == "masked" else [1, 2, 3, 4])
        assert (rows[0]["distance"] is None) == (role == "masked")


AGGREGATES: dict[str, tuple[str, dict[str, Any] | None]] = {
    "of every row": (
        "{ trips_aggregate { aggregate { count sum { fare meter } avg { fare } "
        "max { id ratio day } } } }",
        None,
    ),
    "of the rows a variable picks": (
        "query($n: Int!) { trips_aggregate(where: {id: {_lte: $n}}) "
        "{ aggregate { count sum { fare } } } }",
        {"n": 2},
    ),
    "of a table read at its source": (
        '{ live_trips_aggregate(where: {zone: {name: {_eq: "north"}}}) '
        "{ aggregate { count sum { fare } } } }",
        None,
    ),
    "with its rows": (
        "{ trips_aggregate(order_by: {id: asc}) { aggregate { count } nodes { id fare } } }",
        None,
    ),
}


@pytest.mark.parametrize("logged", [True, False], ids=["audited", "not audited"])
@pytest.mark.parametrize("name", AGGREGATES)
@pytest.mark.parametrize("role", ["analyst", "masked"])
def test_a_kept_aggregate_is_answered_and_recorded_as_python_does(on, name, role, logged):
    query, variables = AGGREGATES[name]
    _query_log(on.boot, logged)
    answer = _is_pythons_own(
        on, graphql._ask, query, variables, role=role, records=2, logged=logged
    )
    assert "errors" not in json.loads(answer.body), answer


def test_a_parameters_other_values_are_answered_from_the_same_read(on):
    sql, _ = READS["a bound number"]
    _stays_kept(on.boot, sql, [1])
    for value in (0, 2, 3, 99):
        served = _state(on.boot)["served"]
        kept = _ask(on.boot, sql, [value])
        assert _state(on.boot)["served"] == served + 1
        assert kept == _ask(on.boot, sql, [value], **_PYTHONS)


def test_a_sessions_value_is_read_as_python_reads_it(on):
    """REQ-1682. The PostgreSQL engine compares a column with a parameter as with the literal, as a
    PostgreSQL source does. An engine read by its own driver is Python's, as GraphQL's is."""
    sql = "SELECT id, zone_id FROM sales.trips ORDER BY id"
    pythons = _ask(on.boot, sql, role="member", **_PYTHONS)
    assert _ids(pythons) == [1, 4]
    if on.engine == "pg":
        _stays_kept(on.boot, sql, role="member")
        assert _ask(on.boot, sql, role="member") == pythons
    else:
        assert _never_kept(on.boot, sql, role="member") == pythons


def _ids(answer: Answer) -> list[int]:
    assert answer.status == 200, answer
    return [row["id"] for row in json.loads(answer.body)["data"]["sql"]]


def test_a_result_within_the_threshold_is_kept_and_one_over_it_is_pythons(on):
    """REQ-1224: the kept statement reads no more than one row past the threshold."""
    sql = "SELECT id FROM sales.many WHERE id > $1 ORDER BY id"
    _set(on.boot, redirect__enabled=True, redirect__threshold=2)
    try:
        few = [_ROWS - 2]
        _stays_kept(on.boot, sql, few)
        assert _ask(on.boot, sql, few) == _ask(on.boot, sql, few, **_PYTHONS)
        assert _ids(_ask(on.boot, sql, few)) == [_ROWS - 1, _ROWS]
        served = _state(on.boot)["served"]
        over = _ask(on.boot, sql, [0])
        assert _state(on.boot)["served"] == served
        pythons = _ask(on.boot, sql, [0], **_PYTHONS)
        assert over.status == pythons.status
        assert json.loads(over.body).keys() == json.loads(pythons.body).keys()
    finally:
        _set(on.boot, redirect__enabled=None, redirect__threshold=None)


def test_an_answer_of_many_rows_is_pythons_to_the_byte(on):
    sql = f"SELECT id, label FROM sales.many ORDER BY id LIMIT {_ROWS}"
    _query_log(on.boot, False)
    _set(on.boot, limits__default_row_limit=2 * _ROWS)
    try:
        answer = _is_pythons_own(on, _ask, sql, None, records=1, logged=False)
        assert len(_ids(answer)) == _ROWS
    finally:
        _set(on.boot, limits__default_row_limit=None)


def test_a_row_limit_that_cuts_the_answer_is_told_as_python_tells_it(on):
    sql = "SELECT t.id FROM sales.trips t WHERE t.id > $1 ORDER BY t.id"
    _set(on.boot, limits__default_row_limit=2)
    try:
        _stays_kept(on.boot, sql, [3])
        cut, served = _ask(on.boot, sql, [0]), _state(on.boot)["served"]
        assert cut == _ask(on.boot, sql, [0], **_PYTHONS)
        assert _state(on.boot)["served"] == served
        assert "warnings" in json.loads(cut.body)["extensions"]
    finally:
        _set(on.boot, limits__default_row_limit=None)


def test_the_engines_failure_is_answered_as_python_answers_it(on, postgres):
    sql, _ = READS["a join read at its sources"]
    _query_log(on.boot, True)
    _stays_kept(on.boot, sql)
    with psycopg.connect(postgres.dsn(on.boot.database), autocommit=True) as conn:
        conn.execute("ALTER TABLE public.live_trips RENAME TO trips_away")
        try:
            on.records.settled()
            failed = _ask(on.boot, sql)
            kept = on.records.rest()
            on.records.settled()
            pythons = _ask(on.boot, sql, **_PYTHONS)
            its = on.records.rest()
        finally:
            conn.execute("ALTER TABLE public.trips_away RENAME TO live_trips")
    assert failed.status == 400
    assert failed == pythons
    assert [r["status_code"] for r in kept] == [r["status_code"] for r in its] != []
    assert _ask(on.boot, sql).status == 200


#: Each of ``n`` rows joined with every one of the table, and one row answered.
_JOINED = (
    "SELECT count(*) AS n, max(a.label || b.label) AS last FROM sales.many a "
    'JOIN sales.many b ON a."of" = b."of" WHERE a.id <= $1'
)


def test_a_kept_read_ends_at_the_requests_deadline_as_python_ends_it(on):
    _query_log(on.boot, True)
    _set(on.boot, limits__request_timeout=2)
    try:
        _stays_kept(on.boot, _JOINED, [1])
        on.records.settled()
        start = time.monotonic()
        late = _ask(on.boot, _JOINED, [_ROWS])
        assert 1.5 < time.monotonic() - start < 10
        kept = on.records.rest()
        on.records.settled()
        pythons = _ask(on.boot, _JOINED, [_ROWS], **_PYTHONS)
        assert late.status == 504
        assert late == pythons
        assert [r["status_code"] for r in kept] == [r["status_code"] for r in on.records.rest()]
        _until(lambda: _ask(on.boot, _JOINED, [1]).status == 200)
    finally:
        _set(on.boot, limits__request_timeout=None)


def test_the_processors_time_a_kept_read_takes(on, capsys):
    """CPU and requests a second, on one connection, by each path."""
    _query_log(on.boot, False)
    reads = {
        "SQL, one row": ("/data/sql", READS["a bound number"][0], [3]),
        "SQL aggregate": ("/data/sql", *READS["an aggregate"]),
        "GraphQL aggregate": ("/data/graphql", *AGGREGATES["of the rows a variable picks"]),
    }
    worker = psutil.Process(on.boot.worker_pids()[0])
    said = {}
    for name, (path, text, given) in reads.items():
        if path == "/data/sql":
            body = _sent(text, given, {})
            _stays_kept(on.boot, text, given)
        else:
            body = json.dumps({"query": text, "variables": given}).encode()
            _stays_kept(on.boot, text, given, ask=graphql._ask)
        for by, headers, count in (("Python", _PYTHONS, 200), ("kept", {}, 1000)):
            sent = {"X-Provisa-Role": "analyst", **headers}
            with _connect(on.boot) as sock:
                _send(sock, "POST", path, body, sent)
                served, times = _state(on.boot)["served"], worker.cpu_times()
                start = time.monotonic()
                for _ in range(count):
                    assert _send(sock, "POST", path, body, sent).status == 200
                took = time.monotonic() - start
                time.sleep(1.0)  # what is left to settle is the requests' too
                after = worker.cpu_times()
            cpu = (after.user + after.system - times.user - times.system) / count * 1000
            said[name, by] = cpu
            assert (_state(on.boot)["served"] - served > count * 0.9) == (by == "kept")
            with capsys.disabled():
                print(
                    f"\n{on.engine} engine, {name}, {by}: {cpu:.3f} ms of CPU a request, "
                    f"{count / took:.0f} requests a second"
                )
    for name in reads:
        assert said[name, "kept"] < said[name, "Python"], said
