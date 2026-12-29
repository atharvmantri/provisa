"""WIP probe (removed before landing): every reader of the probe view, from boot on."""

import asyncio
import time
import urllib.request

import pytest

from tests.integration import test_pgwire_passthrough_event_loops_e2e as t

pytestmark = [pytest.mark.integration]


async def _patch():
    import asyncpg

    conn = await asyncpg.connect(t._source_dsn())
    try:
        await conn.execute(
            "ALTER TABLE ptloop.readers ADD at timestamptz DEFAULT clock_timestamp()"
        )
        await conn.execute(
            "ALTER TABLE ptloop.readers ADD app text DEFAULT current_setting('application_name')"
        )
        await conn.execute("ALTER TABLE ptloop.readers ADD pid int DEFAULT pg_backend_pid()")
        await conn.execute(
            "CREATE OR REPLACE FUNCTION ptloop.note_reader() RETURNS int LANGUAGE sql VOLATILE AS $$ "
            "INSERT INTO ptloop.readers (statement) VALUES (current_query()); SELECT 1 $$"
        )
    finally:
        await conn.close()


_seed = t._seed


async def _seed_and_patch():
    await _seed()
    await _patch()


t._seed = _seed_and_patch


@pytest.fixture(
    params=[
        pytest.param(("main:app", "auto"), id="uvloop"),
        pytest.param(("tests.integration.stdlib_loop_app:app", "asyncio"), id="stdlib"),
    ]
)
def server(request):
    from tests.integration.isolated_server import IsolatedServer

    app, loop = request.param
    asyncio.run(t._seed())
    srv = IsolatedServer(
        f"ptprobe_{request.param_index}",
        engine="duckdb",
        enable_pgwire=True,
        config="tests/fixtures/pg_passthrough_loop_config.yaml",
        control_plane="own",
        app=app,
        loop=loop,
        health="/health",
    )
    try:
        srv.start()
        yield srv
    finally:
        srv.stop_process()
        asyncio.run(t._source("DROP SCHEMA IF EXISTS ptloop CASCADE"))


def test_dump(server):
    out = []

    def now(what):
        out.append((what, asyncio.run(t._source("SELECT clock_timestamp()"))[0][0].isoformat()))

    now("healthy")
    asyncio.run(t._read_binary(server.pgwire_port))
    now("read 1 done")
    while True:
        try:
            with urllib.request.urlopen(f"{server.base_url}/ready", timeout=5):
                break
        except Exception:
            time.sleep(0.1)
    now("ready")
    time.sleep(45)
    now("before read 2")
    asyncio.run(t._read_binary(server.pgwire_port))
    now("read 2 done")
    time.sleep(20)
    rows = asyncio.run(t._source("SELECT at, app, pid, statement FROM ptloop.readers ORDER BY at"))
    lines = [f"{w}: {a}" for w, a in out] + [
        f"{r[0].isoformat()} {r[1]!r} {r[2]} {r[3][:700]}" for r in rows
    ]
    log = [
        x
        for x in server.dump_stderr_debug().splitlines()
        if "ptloop" in x or "wide_probe" in x or "startup phase" in x
    ]
    raise AssertionError("\n".join(["READERS", *lines, "LOG", *log[-60:]]))
