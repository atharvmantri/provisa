# Copyright (c) 2026 Kenneth Stott
# Canary: 0b7e4a35-61c8-4d2f-9f0a-c2d85e13b974
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-788: every statement the engine runs asks of the files it reads, where the engine runs it
(``federation.file_reads``): each terminal of ``EngineRuntime``, on DuckDB and PostgreSQL, for a
file, a folder and a Parquet file replaced since the source's server was started."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlglot

from provisa.core.models import Column, Source, SourceType
from provisa.federation import file_reads
from provisa.federation import pgwire_replica as pr
from provisa.federation.engine import (
    build_duckdb_engine,
    build_pg_engine,
    build_trino_engine,
)
from provisa.federation.execution_auth import GovernedPlanAuth, system_auth
from provisa.federation.replica_address import ReplicaRoute, ReplicaRoutes
from provisa.federation.runtime import EngineRuntime
from provisa.file_source.parquet_brotli import BrotliParquetRefused
from provisa.pgwire._pipeline import _mint_stamp
from provisa.pgwire.pg_passthrough import PassthroughError

_ENGINES = {"duckdb": build_duckdb_engine, "pg": build_pg_engine, "trino": build_trino_engine}
_CSV = "id,amount\n1,10\n"


def _state(**more):
    state = {
        "source_types": {"drop": "files", "drop-two": "files", "crm": "postgresql", "p": "parquet"},
        "source_catalogs": {"drop": "drop", "drop-two": "drop_two", "crm": "crm", "p": "p"},
        "tables": [
            {"source_id": "drop", "schema_name": "drop", "table_name": "a"},
            {"source_id": "drop-two", "schema_name": "drop_two", "table_name": "a"},
            {"source_id": "crm", "schema_name": "public", "table_name": "a"},
        ],
        "replica_routes": ReplicaRoutes(),
        "view_sql_map": {},
        "schema_build_cache": {"tables": []},
    }
    return SimpleNamespace(**{**state, **more})


def _tree(sql: str):
    return sqlglot.parse_one(sql, read="postgres")


def _governed() -> GovernedPlanAuth:
    return GovernedPlanAuth(_mint_stamp())


@pytest.mark.parametrize(
    ("engine", "sql", "served"),
    [
        ("duckdb", 'SELECT * FROM "drop"."drop"."a" JOIN crm.public.a ON TRUE', {"drop": {"a"}}),
        (
            "duckdb",
            'SELECT * FROM (SELECT * FROM "drop"."drop"."ld__b") t, "drop"."drop"."a", '
            '"drop_two"."drop_two"."a"',
            {"drop": {"a", "ld__b"}, "drop-two": {"a"}},
        ),
        ("duckdb", "SELECT * FROM crm.public.a", {}),
        ("duckdb", "SELECT 1", {}),
        ("duckdb", 'WITH "drop" AS (SELECT 1 AS x) SELECT * FROM "drop"', {}),
        # DuckDB reads a parquet source itself.
        ("duckdb", 'SELECT * FROM "p"."p"."a"', {}),
        ("pg", 'SELECT * FROM "drop_drop"."a" JOIN "crm_public"."a" ON TRUE', {"drop": {"a"}}),
        # The schema begins with both sources' catalogs; the registered table says whose it is.
        ("pg", 'SELECT * FROM "drop_two_drop_two"."a"', {"drop-two": {"a"}}),
        ("pg", 'SELECT * FROM "drop_two_drop_two"."new"', {"drop": {"new"}, "drop-two": {"new"}}),
    ],
)
def test_what_a_statement_reads_of_files_is_read_from_its_tree(engine, sql, served):
    read = file_reads.files_read(_ENGINES[engine](), _state(), _tree(sql), _governed())
    assert (read.served, read.in_engine) == (served, set())


def test_an_engine_that_holds_the_adapter_is_asked_of_its_own_files():
    sql = 'SELECT * FROM "drop"."drop"."a" JOIN "crm"."public"."a" ON TRUE'
    read = file_reads.files_read(build_trino_engine(), _state(), _tree(sql), _governed())
    assert (read.served, read.in_engine) == ({}, {"drop"})


def test_a_table_read_from_its_replica_is_the_table_to_a_role_and_not_to_the_system():
    routes = {
        ("drop", "drop", "a"): ReplicaRoute("drop", "a", (None, "replicas", "drop__drop__a")),
        ("crm", "public", "a"): ReplicaRoute("crm", "a", (None, "replicas", "crm__public__a")),
    }
    tree = _tree('SELECT * FROM "replicas"."drop__drop__a", "replicas"."crm__public__a"')
    state = _state(replica_routes=ReplicaRoutes(routes=routes))
    engine = build_pg_engine()
    assert file_reads.files_read(engine, state, tree, _governed()).served == {"drop": {"a"}}
    assert not file_reads.files_read(engine, state, tree, system_auth("upkeep", "-"))
    kept = ReplicaRoutes(routes=routes, kept_sources=frozenset({"drop"}))
    assert not file_reads.files_read(engine, _state(replica_routes=kept), tree, _governed())


def test_a_statement_that_does_not_say_what_it_reads_is_not_run_beside_files():
    engine = build_duckdb_engine()
    with pytest.raises(RuntimeError, match="without its tree"):
        file_reads.files_read(engine, _state(), None, _governed())
    assert not file_reads.files_read(engine, _state(source_types={}), None, _governed())


# -- every terminal --------------------------------------------------------------------------------


class _Ran(Exception):
    """The engine was given the statement."""


#: What the engine's backend runs a statement with.
_RUNS = {
    "execute",
    "execute_sync",
    "execute_arrow",
    "execute_stream",
    "execute_read",
    "kept_read",
    "lent_read",
    "describe_sync",
    "ctas_redirect",
    "write_result_file",
    "refresh_live_relations",
    "borrow_raw_pg_connection",
}


class _Backend:
    """The engine's own backend, but whatever runs a statement on it says so and runs none."""

    local_result_formats = frozenset({"parquet"})

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name):
        if name not in _RUNS:
            return getattr(self._real, name)

        def _run(*_a, **_k):
            raise _Ran(name)

        return _run


async def _terminal(rt: EngineRuntime, name: str, tree) -> object:
    statement, auth = rt.bound(tree, ()), _governed()
    if name == "describe_engine_sync":
        return rt.describe_engine_sync(statement)
    if name == "ctas_redirect":
        return rt.ctas_redirect(tree, "parquet", (), authorization=auth)
    if name == "write_result_file":
        return rt.write_result_file(statement, "parquet", "out.parquet", authorization=auth)
    if name == "execute_pg_engine_passthrough":
        return rt.execute_pg_engine_passthrough(
            statement.text, None, [1], tree=tree, described_oids=None, authorization=auth
        )
    more = {"kept": True} if name == "execute_engine_read" else {}
    ran = getattr(rt, name)(statement, authorization=auth, **more)
    return await ran if inspect.isawaitable(ran) else ran


_TERMINALS = (
    "execute_engine",
    "execute_engine_sync",
    "execute_engine_lent",
    "execute_engine_kept",
    "execute_engine_arrow",
    "execute_engine_stream",
    "execute_engine_read",
    "execute_pg_engine_passthrough",
    "describe_engine_sync",
    "ctas_redirect",
    "write_result_file",
)
#: Hands a statement to :meth:`EngineRuntime.execute_engine`, or a source's own driver.
_DISPATCH = {"execute"}


def test_every_terminal_of_the_engine_is_held_to_it():
    """A terminal added later is added to ``_TERMINALS``, and so to what each is tested for."""
    authorized = {
        name
        for name, method in inspect.getmembers(EngineRuntime, inspect.isfunction)
        if "authorization" in inspect.signature(method).parameters and not name.startswith("_")
    }
    # ``reads_files`` runs nothing; describing a statement is authorized by nothing.
    assert authorized - _DISPATCH - {"reads_files"} == set(_TERMINALS) - {"describe_engine_sync"}


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A folder whose server runs, and what replaces each of its files."""
    folder, beside = tmp_path / "drop", tmp_path / "beside"
    (folder / "ld").mkdir(parents=True)
    beside.mkdir()
    for at in (folder / "a.csv", folder / "lf.csv", folder / "ld" / "b.csv", beside / "b.csv"):
        at.write_text(_CSV)
    pq.write_table(pa.table({"id": [1]}), folder / "bp.parquet", compression="zstd")
    monkeypatch.setattr(pr, "server_state_dir", lambda *_a: tmp_path / "state")
    (tmp_path / "bundle" / "bin").mkdir(parents=True)
    process = SimpleNamespace(poll=lambda: None, terminate=lambda: None, pid=0)
    replica = pr.ConnectorReplica(
        Source(id="drop", type=SourceType.files, path=str(folder)),
        resolver=SimpleNamespace(resolve=lambda _spec: tmp_path / "bundle"),  # type: ignore[arg-type]
        spawn=lambda *_a, **_k: process,
        health_check=lambda *_a: True,
        port_is_free=lambda _port: True,
        prepare_catalog=lambda *_a: None,
    )
    replica.start()
    monkeypatch.setattr(pr, "_served_by", lambda sid: replica if sid == "drop" else None)

    def _replaced(what: str) -> None:
        if what == "file":
            (folder / "lf.csv").unlink()
            (folder / "lf.csv").symlink_to(beside / "b.csv")
        elif what == "folder":
            (folder / "ld" / "b.csv").unlink()
            (folder / "ld").rmdir()
            (folder / "ld").symlink_to(beside)
        else:
            pq.write_table(pa.table({"id": [8]}), folder / "bp.parquet", compression="brotli")

    return _replaced


@pytest.mark.parametrize("engine", ["duckdb", "pg"])
@pytest.mark.parametrize("what", ["file", "folder", "brotli"])
@pytest.mark.parametrize("name", _TERMINALS)
async def test_a_terminal_runs_no_statement_over_a_file_replaced_since(source, engine, what, name):
    rt = EngineRuntime(_ENGINES[engine](), _state())
    rt._backend = _Backend(rt._backend)  # noqa: SLF001
    rt.require = lambda _capability: None  # type: ignore[method-assign]
    at = '"drop"."drop"' if engine == "duckdb" else '"drop_drop"'
    table = {"file": "lf", "folder": "ld__b", "brotli": "bp"}[what]
    tree = _tree(f'SELECT "id" FROM {at}."{table}"')
    with pytest.raises(_Ran):
        await _terminal(rt, name, tree)
    source(what)
    if name == "execute_engine_kept":
        assert await _terminal(rt, name, tree) is None  # Python answers it, and is refused
        return
    refused = BrotliParquetRefused if what == "brotli" else file_reads.TableReadOutsideSource
    with pytest.raises(refused) as said:
        await _terminal(rt, name, tree)
    if what != "brotli":
        assert "is a link that leads out of it" in str(said.value)
        assert said.value.code == "schema.file_outside_source_glob"
        # The source's other tables are read.
        with pytest.raises(_Ran):
            await _terminal(rt, name, _tree(f'SELECT "id" FROM {at}."a"'))


async def test_a_read_past_the_attach_waits_for_a_server_that_does_not_run(source, monkeypatch):
    """A kept read and a passthrough run on what is attached already: with no server to ask, the
    statement is run by the terminal that attaches it."""
    monkeypatch.setattr(pr, "_served_by", lambda _sid: None)
    rt = EngineRuntime(build_duckdb_engine(), _state())
    rt._backend = _Backend(rt._backend)  # noqa: SLF001
    tree = _tree('SELECT "id" FROM "drop"."drop"."a"')
    assert await _terminal(rt, "execute_engine_kept", tree) is None
    with pytest.raises(PassthroughError):
        await _terminal(rt, "execute_pg_engine_passthrough", tree)
    with pytest.raises(_Ran):
        await _terminal(rt, "execute_engine_sync", tree)


@pytest.mark.parametrize("engine", ["duckdb", "pg"])
@pytest.mark.parametrize("what", ["file", "folder", "brotli"])
@pytest.mark.parametrize(
    "run", ["run_as_system", "run_as_system_sync", "read_as_system", "stream_as_system"]
)
async def test_the_systems_own_reads_are_asked_of_too(source, engine, what, run):
    """A view's refresh, a table made hot, a source's rows landed and a replica's build read a
    source's own tables through these."""
    from provisa.federation import execution_auth

    rt = EngineRuntime(_ENGINES[engine](), _state())
    rt._backend = _Backend(rt._backend)  # noqa: SLF001
    rt.require = lambda _capability: None  # type: ignore[method-assign]
    at = '"drop"."drop"' if engine == "duckdb" else '"drop_drop"'
    table = {"file": "lf", "folder": "ld__b", "brotli": "bp"}[what]
    tree = _tree(f'SELECT "id" FROM {at}."{table}"')

    async def _read():
        ran = getattr(execution_auth, run)(rt, tree, "upkeep")
        return await ran if inspect.isawaitable(ran) else ran

    with pytest.raises(_Ran):
        await _read()
    source(what)
    with pytest.raises((BrotliParquetRefused, file_reads.TableReadOutsideSource)):
        await _read()


@pytest.mark.parametrize(("schema", "kept"), [("drop_drop", False), ("crm_public", True)])
def test_a_read_sent_to_a_lent_connection_is_kept_only_where_it_reads_no_file(
    monkeypatch, schema, kept
):
    """A kept read on PostgreSQL is sent by the encoder on a connection the engine lent, past the
    terminals: one that reads files is answered in Python each time (REQ-2404)."""
    from provisa.api import kept_reads
    from provisa.pgwire import _pipeline
    from provisa.transpiler.router import Route
    from tests.helpers import stand_in_plan

    state = _state()
    state.federation_engine = EngineRuntime(build_pg_engine(), state)
    monkeypatch.setattr(_pipeline, "wakes_engine", lambda _state: False)
    plan = stand_in_plan(
        route=Route.ENGINE,
        stamp=_mint_stamp(),
        sources={"drop" if schema == "drop_drop" else "crm"},
        physical_tree=_tree(f'SELECT "id" FROM "{schema}"."a" LIMIT 5'),
    )
    if kept:
        kept_reads.check_route(plan, ("int4",), state)
    else:
        with pytest.raises(kept_reads.Pythons, match="files it reads are asked of"):
            kept_reads.check_route(plan, ("int4",), state)


async def _hot_table(rt: EngineRuntime, schema: str, table: str) -> None:
    from provisa.cache.hot_tables import HotTableManager

    manager = object.__new__(HotTableManager)

    async def _reading(_table_id):
        return object()

    manager.reading = _reading  # type: ignore[method-assign] -- held: nothing refuses it
    await manager.load_table(rt, 1, table, schema, "drop", "id", {"id": "integer"})


def _registered(schema: str, table: str) -> SimpleNamespace:
    column = Column(name="id", data_type="integer", visible_to=[])
    return SimpleNamespace(table_name=table, schema_name=schema, columns=[column])


async def _event_rows(rt: EngineRuntime, schema: str, table: str) -> None:
    from provisa.events.source_loader import engine_table_rows

    await engine_table_rows(rt, SimpleNamespace(id="drop"), _registered(schema, table))


async def _event_keys(rt: EngineRuntime, schema: str, table: str) -> None:
    from provisa.events.source_loader import SourceRowLoader

    source = Source(id="drop", type=SourceType.files, path="/drop")
    await SourceRowLoader(rt).load_keys(source, _registered(schema, table), ["id"], [(1,)])


async def _replica_build(rt: EngineRuntime, schema: str, table: str) -> None:
    from sqlglot import exp

    from provisa.federation.replica_source import EngineTableSource

    of = exp.table_(table, db=schema, catalog="drop", quoted=True)
    read = EngineTableSource(rt, of, in_place=True, projection=[exp.column("id")], where=None)
    async for _batch in read.batches(10):
        pass


@pytest.mark.parametrize("engine", ["duckdb", "pg"])
@pytest.mark.parametrize("what", ["file", "folder", "brotli"])
@pytest.mark.parametrize("read", [_hot_table, _event_rows, _event_keys, _replica_build])
async def test_what_reads_a_source_for_itself_is_refused_too(source, engine, what, read):
    rt = EngineRuntime(_ENGINES[engine](), _state())
    rt._backend = _Backend(rt._backend)  # noqa: SLF001
    rt.require = lambda _capability: None  # type: ignore[method-assign]
    table = {"file": "lf", "folder": "ld__b", "brotli": "bp"}[what]
    with pytest.raises(_Ran):
        await read(rt, "drop", table)
    source(what)
    with pytest.raises((BrotliParquetRefused, file_reads.TableReadOutsideSource)):
        await read(rt, "drop", table)
