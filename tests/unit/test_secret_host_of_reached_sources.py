# Copyright (c) 2026 Kenneth Stott
# Canary: 3f6b2c1e-94d7-4a58-8b0e-6d1c7a2f5e93
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A built-in source reached by host and port (REQ-2486, REQ-2487, REQ-2491) says at its save which
host its secret goes to: one saved for that host is given there, by the save's own read and by the
worker the save prepares, and one saved for another is refused before anything is sent (REQ-2457).
A neo4j source's address and login are asked about where they are saved."""

# Requirements: REQ-2457, REQ-2486, REQ-2487, REQ-2491

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select

from provisa.api.admin import _secret_hosts as sh
from provisa.api.admin._code_source_registration import record_code
from provisa.api.admin.schema_mutation import _reached
from provisa.api.errors import ApiError
from provisa.codesource import services
from provisa.codesource import source as code_source
from provisa.core.models import GraphQLRemoteConfig
from provisa.core.schema_org import sources
from tests.unit.gate_identity import grant
from tests.unit.test_landing_ttl_admin import _db, _mutation
from tests.unit.test_secret_hosts import ORG, A, B, _info, _input, _put, admin, vault  # noqa: F401

pytestmark = pytest.mark.unit

REF = "${secret:PG}"
VALUE = "tok-VALUE"
HERE = "127.0.0.1"
BASIC = "Basic " + base64.b64encode(f"reader:{VALUE}".encode()).decode()


class Remote:
    """A server answering a source's metadata reads; the authorization of each request."""

    def __init__(self) -> None:
        self.asked: list[str | None] = []
        self.port = 0

    def answer(self, path: str) -> Any:
        if path == "/v1/statement":
            return {"id": "q1", "data": [["s", "t", "id", "bigint"]]}
        if path == "/_mapping":
            return {"t": {"mappings": {"properties": {"id": {"type": "long"}}}}}
        if path == "/_alias":
            return {"t": {"aliases": {}}}
        if path == "/api/v1/series":
            return {"status": "success", "data": [{"__name__": "up", "job": "x"}]}
        assert path == "/api/v1/metadata", path
        return {"status": "success", "data": {"up": [{"type": "gauge", "help": "", "unit": ""}]}}


@pytest.fixture
def remote() -> Iterator[Remote]:
    served = Remote()

    class _Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            served.asked.append(self.headers.get("Authorization"))
            data = json.dumps(served.answer(self.path.split("?")[0])).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _answer  # noqa: N815 -- http.server's names

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((HERE, 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    served.port = server.server_address[1]
    try:
        yield served
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def saving(admin, tmp_path, monkeypatch):  # noqa: F811
    """A save in the org, its folder ready, and what each save prepared: its mapping."""
    from provisa.api.app import state
    from provisa.core import org_files
    from provisa.core.request_context import reset_current_org, set_current_org

    monkeypatch.setattr(org_files, "data_dir", lambda: tmp_path / "data")
    (tmp_path / "data" / "orgs" / ORG).mkdir(parents=True)
    ctx = code_source.Context(
        cache_root=tmp_path / "cache",
        registries=[],
        egress=[],
        admin_db=admin,
        org_id=ORG,
        model_db=None,
        bundles=tmp_path / "cache" / "code-bundles",
    )

    async def context(_state):
        return ctx

    prepared: list[services.ServiceGrant] = []
    real = code_source.granted

    def granted(command, source_id, config, given):
        made = real(command, source_id, config, given)
        prepared.append(made.services)
        return made

    monkeypatch.setattr(code_source, "context_for", context)
    monkeypatch.setattr(code_source, "_prepared", {})
    monkeypatch.setattr(code_source, "granted", granted)
    monkeypatch.setattr("provisa.codesource.attach.reads_natively", lambda *_a: False)
    monkeypatch.setattr(state, "config", SimpleNamespace(graphql_remote=GraphQLRemoteConfig()))
    bound = set_current_org(ORG)
    yield prepared
    reset_current_org(bound)


async def _save(source_type: str, port: int):
    given = _input(HERE, type=source_type, port=port, database="lake/s", username="reader")
    mapping: dict = {}
    refused = await record_code(
        given.id, source_type, mapping, None, base_url=None, reached=_reached(given, REF)
    )
    return refused, mapping


REACHED = [("trino", BASIC), ("elasticsearch", BASIC), ("prometheus", f"Bearer {VALUE}")]


@pytest.mark.parametrize(("source_type", "sent"), REACHED)
async def test_a_secret_is_given_to_the_host_it_was_saved_for(
    admin,  # noqa: F811
    saving,
    remote,
    source_type,
    sent,
):
    await _put(admin, value=VALUE, hosts=[HERE], replace=False)
    refused, mapping = await _save(source_type, remote.port)
    assert refused is None, refused
    assert remote.asked and set(remote.asked) == {sent}
    assert mapping["secrets"] == {"credential": REF}
    # The worker the save prepared reads its secret for the same host.
    [grant] = saving
    assert await services._resolve(grant, "credential", grant.secrets["credential"]) == VALUE


@pytest.mark.parametrize(("source_type", "sent"), REACHED[:2])
async def test_the_form_s_save_stores_the_source_with_its_reference(
    admin,  # noqa: F811
    saving,
    control_plane,
    remote,
    monkeypatch,
    source_type,
    sent,
):
    """``createSource``, whole: every check it makes and the row it stores."""
    from provisa.api.admin import schema_mutation
    from provisa.api.app import state
    from provisa.api.org_runtime import OrgRuntime

    await _put(admin, value=VALUE, hosts=[HERE], replace=False)
    monkeypatch.setitem(state.org_registry._runtimes, ORG, OrgRuntime(org_id=ORG))
    pools = MagicMock(add=AsyncMock(), remove=AsyncMock())
    monkeypatch.setattr(state, "source_pools", pools, raising=False)
    engine = MagicMock()
    engine.engine.unreachable_reason.return_value = None  # the engine reads the source
    monkeypatch.setattr(state, "federation_engine", engine, raising=False)
    none = AsyncMock(return_value=None)
    monkeypatch.setattr(schema_mutation, "_refuse_over_source_limit", none)
    monkeypatch.setattr(schema_mutation, "_register_source_on_engine", lambda *_a: None)
    monkeypatch.setattr(schema_mutation, "_analyze_source_on_engine", none)
    monkeypatch.setattr(schema_mutation, "_publish_and_index", none)
    info, request = grant(monkeypatch, "source_registration", state=state)
    request.headers = {}  # nothing agreed to
    given = _input(HERE, type=source_type, port=remote.port, database="lake/s", username="reader")
    given.id = "fresh"
    async with _db(control_plane) as db:
        mutation, alone = _mutation(db)
        with alone:
            result = await mutation.create_source(info, given)
        assert result.success, result
        async with db.acquire() as conn:
            row = (await conn.execute_core(select(sources).where(sources.c.id == "fresh"))).one()
    assert (row.type, row.host, row.password_ref) == (source_type, HERE, REF)
    assert remote.asked and set(remote.asked) == {sent}
    for added in pools.add.await_args_list:  # its driver's own connection, where it has one
        assert (added.kwargs["host"], added.kwargs["password"]) == (HERE, VALUE)


@pytest.mark.parametrize("source_type", [t for t, _ in REACHED])
async def test_a_secret_saved_for_another_host_is_refused_by_both_and_not_sent(
    admin,  # noqa: F811
    saving,
    remote,
    source_type,
):
    await _put(admin, value=VALUE, hosts=[A], replace=False)
    refused, _ = await _save(source_type, remote.port)
    assert refused is not None and not refused.success
    assert A in refused.message and HERE in refused.message
    assert VALUE not in refused.message
    assert remote.asked == [] and saving == []


# ---------------------------------------------------------------- neo4j


async def test_a_moved_neo4j_source_is_asked_about_at_its_new_address_alone(admin):  # noqa: F811
    """The save drops the stored ``base_url`` when the form names another host (REQ-295)."""
    await _put(admin, value=VALUE, hosts=[B], replace=False)

    class _NoApi:
        async def execute_core(self, *_a, **_k):
            return SimpleNamespace(fetchone=lambda: None, first=lambda: None)

    given = _input(B, type="neo4j", port=7474, database="neo4j", username="u", password=REF)
    stored = {"id": given.id, "host": A, "port": 7474, "base_url": f"http://{A}:7474"}
    conn: Any = _NoApi()
    assert await sh.source_refusal(_info(), given, stored=stored, conn=conn) is None
    stayed = _input(A, type="neo4j", port=7474, database="neo4j", username="u", password=REF)
    refused = await sh.source_refusal(_info(), stayed, stored=stored, conn=conn)
    assert refused is not None and refused.code == sh.CODE and A in refused.message


async def test_a_neo4j_source_registered_with_a_login_asks_first(admin, monkeypatch):  # noqa: F811
    from provisa.api.admin import neo4j_router as r

    await _put(admin, value=VALUE, hosts=[A], replace=False)
    monkeypatch.setattr(r, "require_capability_request", lambda *_a, **_k: None)
    monkeypatch.setattr(r, "_control_plane", lambda *_a: pytest.fail("saved"))
    body = r.Neo4jSourceRequest(
        source_id="g", host=B, port=7474, database="neo4j", username="u", password=REF
    )
    with pytest.raises(ApiError) as raised:
        await r.register_neo4j_source(body, _info().context["request"])
    assert (raised.value.status_code, raised.value.code) == (409, sh.CODE)


# ---------------------------------------------------------------- one rule for every address


@pytest.mark.parametrize(
    ("asked", "location", "carried"),
    [
        (f"https://{A}/s", f"https://{A}/t", True),
        (f"http://{A}/s", f"https://{A}/s", True),  # the same host asking for TLS
        (f"https://{A}/s", f"http://{A}/s", False),
        (f"https://{A}/s", f"https://{A}:8443/s", False),
        (f"https://{A}/s", f"https://{B}/s", False),
    ],
)
def test_a_redirect_carries_a_key_where_a_next_page_would(monkeypatch, asked, location, carried):
    from provisa.security.sandbox_egress import checked_get

    got: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        got.append(request)
        if len(got) == 1:
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200)

    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **k: real(transport=httpx.MockTransport(answer), **k)
    )
    checked_get(asked, timeout=5, headers={"X-Key": VALUE, "Accept": "text/plain"})
    first, second = got
    assert first.headers["x-key"] == VALUE
    assert ("x-key" in second.headers) is carried
    assert second.headers["accept"] == "text/plain"
