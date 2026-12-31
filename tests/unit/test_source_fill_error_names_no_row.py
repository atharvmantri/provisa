# Copyright (c) 2026 Kenneth Stott
# Canary: ef427344-ab59-496f-aa32-e46efc7a8f84
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""An error met as a source's rows are put in the engine names what failed and holds no value of a
row (REQ-2087).

Each value is one its column cannot hold: a text or a number past BIGINT in an integer column. It
is given to each function that writes a source's rows for a read, and to a statement of a role
with a row rule over each protocol."""

# Requirements: REQ-2087

from __future__ import annotations

import logging
import traceback
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import duckdb
import httpx
import psycopg
import pyarrow as pa
import pytest
import respx
import sqlglot

from provisa.api_source import engine_cache, fill_cache
from provisa.api_source.engine_cache import CacheLocation, create_and_insert
from provisa.api_source.flattener import flatten_response
from provisa.api_source.models import ApiColumn, ApiColumnType
from provisa.cache.values_cte import InlineRows, build_values_cte_sql
from provisa.executor.session import EngineSession
from provisa.federation.runtime import EngineRuntime
from provisa.pgwire.pg_passthrough import (
    BorrowedPgConnection,
    PassthroughFailure,
    open_passthrough,
)
from provisa.security.source_errors import source_errors
from provisa.transpiler.bind_style import BoundStatement
from tests.governed_pg import governed_database
from tests.unit.test_api_fill_cache import BASE, _api_source, _clean, _endpoint, store  # noqa: F401
from tests.unit.test_duckdb_conversion_error_words import (  # noqa: F401  # fixtures and clients
    _flight,
    _http,
    _pgwire,
    in_org,
    shop,
)
from tests.unit.test_sql_endpoint_governance import sql_client  # noqa: F401  # a fixture

_TEXT = "zqsecret"
_NUMBER = 98765432109876543210987
#: What of each value no answer, log or span may hold.
_HELD = (_TEXT, "98765432109876")


def _holds_none(*said: str) -> None:
    for text in said:
        for held in _HELD:
            assert held not in text, text


def _names_no_value(raised: BaseException) -> None:
    _holds_none(str(raised), repr(raised), "".join(traceback.format_exception(raised)))
    led: BaseException | None = raised
    while led is not None:
        _holds_none(repr(led))
        led = led.__cause__ or led.__context__


def _column(name: str, type_: ApiColumnType) -> ApiColumn:
    return ApiColumn(name=name, type=type_)


_COLUMNS = [_column("id", ApiColumnType.integer), _column("region", ApiColumnType.string)]


def _rows(value: Any) -> list[dict]:
    return [{"id": 1, "region": "north"}, {"id": value, "region": _TEXT}]


# --- the reader of an API's answer ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("type_", "value"),
    [
        (ApiColumnType.integer, _TEXT),
        (ApiColumnType.integer, [_TEXT]),
        (ApiColumnType.integer, float("inf")),
        (ApiColumnType.number, _TEXT),
        (ApiColumnType.number, {"a": _TEXT}),
        (ApiColumnType.boolean, _TEXT),
        (ApiColumnType.date, _TEXT),
        (ApiColumnType.timestamp, _TEXT),
        (ApiColumnType.timestamp, "0001-01-01T00:00+01:00"),
    ],
)
def test_a_value_not_of_its_columns_type_is_refused_by_column_and_type(type_, value):
    with pytest.raises(ValueError) as raised:
        flatten_response([{"held": value}], None, [_column("held", type_)])
    assert str(raised.value) == (
        f"column 'held' was given a value that is not of type {type_.value}"
    )
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    _names_no_value(raised.value)


@pytest.mark.parametrize("value", [_TEXT, _NUMBER])
@respx.mock
async def test_a_fill_that_fails_names_no_value(store, caplog, value):  # noqa: F811
    answer = [{"id": 1, "name": "a"}, {"id": value, "name": "b"}]
    respx.get(f"{BASE}/pets").mock(return_value=httpx.Response(200, json=answer))
    state, _ = store
    with caplog.at_level(logging.DEBUG), pytest.raises((ValueError, duckdb.Error)) as raised:
        await fill_cache.fill(state, _endpoint(), _api_source(), [{"status": "x"}], ttl=300)
    _names_no_value(raised.value)
    _holds_none(caplog.text)


# --- each function that writes the rows -----------------------------------------------------------


def _session(con: duckdb.DuckDBPyConnection) -> EngineSession:
    return EngineSession(con, dialect="duckdb", placeholder="?")


def _location(schema: str = "cache") -> CacheLocation:
    return CacheLocation(catalog="memory", schema=schema, backend="relational")


@pytest.mark.parametrize("value", [_TEXT, _NUMBER])
def test_an_insert_that_fails_names_no_value(value):
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA cache")
        with pytest.raises(duckdb.ConversionException) as raised:
            create_and_insert(_session(con), _location(), "t", _rows(value), _COLUMNS)
    _names_no_value(raised.value)


@pytest.fixture(scope="module")
def database(embedded_postgres):
    return governed_database(embedded_postgres, "test_source_fill_error_names_no_row")


@pytest.mark.parametrize("value", [_TEXT, _NUMBER])
def test_an_insert_sent_straight_to_the_store_that_fails_names_no_value(
    database, monkeypatch, value
):
    import provisa.api.app as app_mod

    engine = SimpleNamespace(materialize_store=lambda: database.dsn)
    state = SimpleNamespace(federation_engine=SimpleNamespace(engine=engine))
    monkeypatch.setattr(app_mod, "state", state)

    def refused(*_args: Any) -> None:
        raise RuntimeError("NOT_SUPPORTED: this connector creates no table")

    monkeypatch.setattr(engine_cache, "write_table", refused)
    with duckdb.connect() as con, pytest.raises(RuntimeError, match="also failed") as raised:
        create_and_insert(_session(con), _location("public"), "direct", _rows(value), _COLUMNS)
    _names_no_value(raised.value)


@pytest.fixture(params=["duckdb", "postgresql"])
def landing(request, database, tmp_path, bind_org, monkeypatch):
    """The engine's runtime over a real store: the DuckDB engine's own file, or a server's."""
    from provisa.federation import store_writer
    from provisa.federation.duckdb_runtime import DuckDBFederationRuntime
    from provisa.storage import quota

    bind_org("org-a")
    monkeypatch.setattr(quota, "require_storage_headroom", AsyncMock())
    runtime = DuckDBFederationRuntime(materialize_dsn=f"duckdb:///{tmp_path}/store.duckdb")

    class Backend:
        async def land_source_table(self, _state: Any, **given: Any) -> str:
            if request.param == "duckdb":
                return await runtime.land_table(**given)
            if request.param == "sqlite":
                return await store_writer.land(f"sqlite:///{tmp_path}/store.db", **given)
            return await store_writer.land(database.dsn, **given)

        async def append_arrow(self, _state: Any, **given: Any) -> None:
            await runtime.append_arrow(**given)

    yield EngineRuntime(SimpleNamespace(backend=Backend()), SimpleNamespace())  # type: ignore[arg-type]
    runtime.close()


#: Each type, and the values it does not hold.
_NOT_OF_TYPE = [
    (type_, value)
    for type_ in (
        "integer",
        "bigint",
        "numeric(5,2)",
        "boolean",
        "date",
        "timestamp",
        "timestamptz",
        "uuid",
    )
    for value in (_TEXT, _NUMBER, [_TEXT], {"a": _TEXT})
]


@pytest.mark.parametrize(("type_", "value"), _NOT_OF_TYPE)
async def test_a_landing_that_fails_names_no_value(landing, type_, value, request):
    table = f"landed_{_NOT_OF_TYPE.index((type_, value))}"
    on_duckdb = request.node.callspec.params["landing"] == "duckdb"
    if on_duckdb and (type_, value) == ("boolean", _NUMBER):  # a number is a boolean on DuckDB
        columns, rows = [("id", type_)], [{"id": value}]
        await landing.land_source_table(schema="public", table=table, columns=columns, rows=rows)
        return
    with pytest.raises(Exception) as raised:
        await landing.land_source_table(
            schema="public",
            table=table,
            columns=[("id", type_), ("region", "text")],
            rows=_rows(value) if type_ in ("integer", "bigint") else [_rows(value)[1]],
        )
    _names_no_value(raised.value)


@pytest.mark.parametrize("landing", ["sqlite"], indirect=True)
@pytest.mark.parametrize("type_", ["boolean", "date", "timestamp"])
async def test_a_landing_the_client_library_refuses_names_no_value(landing, type_):
    with pytest.raises(Exception) as raised:
        await landing.land_source_table(
            schema="",
            table="landed",
            columns=[("id", type_), ("region", "text")],
            rows=[_rows(_TEXT)[1]],
        )
    _names_no_value(raised.value)


@pytest.mark.parametrize("landing", ["duckdb"], indirect=True)
@pytest.mark.parametrize("values", [pa.array([_TEXT]), pa.array([98765432109876])])
async def test_an_arrow_batch_that_fails_names_no_value(landing, values):
    columns = [("id", "integer")]
    await landing.land_source_table(schema="public", table="batch", columns=columns, rows=[])
    batch = pa.RecordBatch.from_arrays([values], names=["id"])
    with pytest.raises(duckdb.ConversionException) as raised:
        await landing.append_arrow(schema="public", table="batch", columns=columns, batch=batch)
    _names_no_value(raised.value)


def test_a_row_put_in_the_statement_that_fails_names_no_value():
    entry = InlineRows([{"id": _TEXT}], ["id"], column_types={"id": "numeric"})
    with pytest.raises(ValueError) as raised:
        build_values_cte_sql("SELECT id FROM people", "people", entry)
    _names_no_value(raised.value)


def _with_its_rows(value: Any) -> str:
    types = {"id": "integer", "region": "text"}
    entry = InlineRows(_rows(value), ["id", "region"], column_types=types)
    return build_values_cte_sql("SELECT id FROM people WHERE region = 'north'", "people", entry)


@pytest.mark.parametrize("value", [_TEXT, _NUMBER])
@pytest.mark.parametrize("parsed", [True, False])
def test_rows_put_in_a_statement_of_postgresql_that_fails_name_no_value(database, value, parsed):
    sql = _with_its_rows(value)
    tree = sqlglot.parse_one(sql, read="postgres") if parsed else None
    statement = BoundStatement(sql, (), None, lowered=tree, of_a_role=True)
    with psycopg.connect(database.dsn) as conn, pytest.raises(psycopg.DataError) as raised:
        with source_errors(statement):
            conn.execute(sql.encode())
    _names_no_value(raised.value)


@pytest.mark.parametrize("value", [_TEXT, _NUMBER])
def test_rows_put_in_a_statement_read_off_the_wire_that_fails_name_no_value(database, value):
    with psycopg.connect(database.dsn, autocommit=True) as conn:
        borrowed = BorrowedPgConnection(
            fileno=conn.fileno(), ssl_in_use=False, cancel=conn.cancel, release=lambda _: None
        )
        with pytest.raises(PassthroughFailure) as raised:
            read = open_passthrough(lambda: borrowed, _with_its_rows(value), [], [0], None)
            read.cursor.fetch(10)
    assert raised.value.sqlstate in ("22P02", "22003")
    _names_no_value(raised.value)


# --- a statement of a role with a row rule, over each protocol ------------------------------------


@pytest.fixture
async def served(sql_client, shop, tmp_path, monkeypatch):  # noqa: F811
    """The served state, whose role's rule hides the row that fails, over a real engine; and what
    asks it a statement over each protocol."""
    from provisa.federation import native_backend

    # The engine runs alone: the state's control plane is a stand-in with no database to attach.
    for backend in vars(native_backend).values():
        if isinstance(backend, type) and "_attach_control_plane" in vars(backend):
            monkeypatch.setattr(backend, "_attach_control_plane", lambda self, tenant_db: None)
    # Its warning of a stand-in's attribute is itself logged with one, for ever.
    monkeypatch.setattr(logging.getLogger("opentelemetry.attributes"), "disabled", True)
    state = await shop("hidden", "south")
    state.roles = {
        name: {**role, "capabilities": [*role["capabilities"], "query_development"]}
        for name, role in state.roles.items()
    }
    (tmp_path / "store").mkdir()
    state.federation_engine.engine.pin_materialize_store(f"duckdb:///{tmp_path}/store/s.duckdb")
    asks = {
        "http": lambda sql: _http(sql_client, state, sql),
        "pgwire": lambda sql: _pgwire(state, sql),
        "ticket": lambda sql: _flight(state, sql, "ticket"),
        "flight_sql": lambda sql: _flight(state, sql, "flight_sql"),
    }
    return state, asks


async def _flattened(_state: Any) -> tuple[dict, dict, dict]:
    flatten_response(_rows(_TEXT), None, _COLUMNS)
    return {}, {}, {}


async def _inserted(_state: Any) -> tuple[dict, dict, dict]:
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA cache")
        create_and_insert(_session(con), _location(), "t", _rows(_NUMBER), _COLUMNS)
    return {}, {}, {}


def _landed(ttl: int, threshold: int | None = None) -> Any:
    """The rows as a source read for the statement answers them, kept for ``ttl``; with 0 they are
    put in the statement, or over ``threshold`` in a table of its own."""

    async def stage(state: Any) -> tuple[dict, dict, dict]:
        from provisa.api.data import materialization
        from provisa.executor.redirect import RedirectConfig

        table = {
            "table_name": "people",
            "source_id": "shop",
            "cache_ttl": ttl,
            "columns": [
                {"column_name": "id", "data_type": "integer"},
                {"column_name": "region", "data_type": "varchar"},
            ],
        }

        async def answer() -> Any:
            return SimpleNamespace(
                rows=_rows(_TEXT), columns=[("id", "integer"), ("region", "varchar")]
            )

        rewrites: dict = {}
        inline: dict = {}
        with pytest.MonkeyPatch.context() as patched:
            if threshold is not None:
                over = SimpleNamespace(threshold=threshold)
                patched.setattr(RedirectConfig, "from_env", staticmethod(lambda: over))
            await materialization._land_per_statement(
                "people", table, state, rewrites, inline, {"q": 1}, answer
            )
        return rewrites, inline, {}

    return stage


#: How the rows of the source are put in the engine for the statement.
_STAGES = {
    "flattened": _flattened,
    "inserted": _inserted,
    "kept": _landed(60),
    "scratch": _landed(0, threshold=0),
    "inline": _landed(0),
}


@pytest.mark.parametrize("stage", _STAGES)
@pytest.mark.parametrize("protocol", ["http", "pgwire", "ticket", "flight_sql"])
async def test_a_filtered_role_is_told_no_value(
    served, protocol, stage, caplog, otel_spans, monkeypatch
):
    from provisa.api.data import materialization

    state, asks = served
    met: list[str] = []

    async def put(*_args: Any, **_kwargs: Any) -> tuple[dict, dict, dict]:
        met.append(stage)
        return await _STAGES[stage](state)

    monkeypatch.setattr(materialization, "_materialize_api_to_engine_cache", put)
    with caplog.at_level(logging.DEBUG):
        refused, said = await asks[protocol]("SELECT id FROM public.people WHERE id > 0")
    assert met and refused, said
    spans = "".join(span.to_json() for span in otel_spans.get_finished_spans())
    logged = caplog.text
    if stage == "inline":  # each statement is logged as it is run, and this one is given its rows
        ran = ("[EXEC DIRECT]", "[EXEC DIRECT STREAM]")
        lines = logged.splitlines()
        logged = "\n".join(line for line in lines if not any(mark in line for mark in ran))
    # What the client is told is of the rows and not of anything that kept them from being read.
    words = ("not of type integer", "converted", "Conversion Error", "conversion")
    assert any(word in said for word in words), said
    _holds_none(said, logged, spans)


@pytest.mark.parametrize(
    ("protocol", "told_in"),
    [
        ("http", ["answer"]),
        ("pgwire", ["answer", "log"]),
        ("ticket", ["answer", "span"]),
        ("flight_sql", ["answer", "span"]),
    ],
)
async def test_what_an_error_says_is_read_wherever_its_protocol_records_it(
    served, protocol, told_in, caplog, otel_spans, monkeypatch
):
    """The control of the test above: an error of Provisa's own that names a value, told as it is.
    Each protocol answers it, and records it where ``told_in`` says; each has a span."""
    from provisa.api.data import materialization

    _, asks = served

    async def put(*_args: Any, **_kwargs: Any) -> tuple[dict, dict, dict]:
        raise ValueError(f"control {_TEXT}")

    monkeypatch.setattr(materialization, "_materialize_api_to_engine_cache", put)
    with caplog.at_level(logging.DEBUG):
        refused, said = await asks[protocol]("SELECT id FROM public.people WHERE id > 0")
    spans = "".join(span.to_json() for span in otel_spans.get_finished_spans())
    seen = {"answer": said, "log": caplog.text, "span": spans}
    assert refused and spans
    assert [where for where, text in seen.items() if _TEXT in text] == told_in
