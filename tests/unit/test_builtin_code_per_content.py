# Copyright (c) 2026 Kenneth Stott
# Canary: 7b1e5c94-2f6d-4a83-9c07-d58e3a91f6b2
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Two environments of an org hold the same built-in source at addresses of their own (REQ-2267,
REQ-1524): each runs the code its own save wrote, whatever the other has saved since, also once
its worker has ended and started again."""

# Requirements: REQ-2267, REQ-2192, REQ-2495, REQ-1524

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from provisa.codesource import source as code_source
from provisa.codesource import worker as w
from provisa.codesource.arrow_rows import row_schema, schema_text
from provisa.codesource.attach import seed_config_declared_builtin
from provisa.core.models import GraphQLRemoteConfig
from tests.fixtures.sap_gateway.vault import org_vault
from tests.unit.test_odata_source import Service, _rows, saving  # noqa: F401 -- fixture

pytestmark = pytest.mark.unit

_ODATA, _POWERBI = "od-src", "pbi-src"


async def _environment(source_id: str, source_type: str, mapping: dict, path: str, ctx) -> dict:
    """One environment's save of the source: its mapping as recorded."""
    recorded = dict(mapping)
    await seed_config_declared_builtin(
        source_id, source_type, recorded, path, ctx, GraphQLRemoteConfig(), base_url=None
    )
    return recorded


def _end_workers(source_id: str) -> None:
    """The source's workers end, as the idle sweep ends them: the next read starts another."""
    w.pool.reap_idle(0)
    w.pool.stop_source(source_id)


@pytest.fixture
def two_services():
    services = Service(), Service()
    yield services
    for each in services:
        each.stop()


async def test_a_worker_started_again_reads_its_own_environments_odata_service(
    saving,  # noqa: F811
    monkeypatch,
    two_services,
):
    org_vault(monkeypatch)
    monkeypatch.setenv("PROD_TOKEN", "prod-token")
    monkeypatch.setenv("DEV_TOKEN", "dev-token")
    prod, dev = two_services
    ours = await _environment(
        _ODATA,
        "odata",
        {"auth": {"type": "bearer", "token": "${env:PROD_TOKEN}"}},
        prod.root,
        saving.ctx,
    )
    ready = await code_source.prepare(_ODATA, "odata", ours, saving.ctx)
    before = _rows(ready, "Orders", {})
    assert before

    theirs = await _environment(
        _ODATA,
        "odata",
        {"auth": {"type": "bearer", "token": "${env:DEV_TOKEN}"}},
        dev.root,
        saving.ctx,
    )
    asked = len(dev.requests)
    _end_workers(_ODATA)

    again = await code_source.prepare(_ODATA, "odata", ours, saving.ctx)
    assert _rows(again, "Orders", {}) == before
    assert len(dev.requests) == asked  # the other environment's service is not called

    # The other environment reads its own service, and neither save undid the other.
    other = await code_source.prepare(_ODATA, "odata", theirs, saving.ctx)
    asked = len(prod.requests)
    assert _rows(other, "Orders", {})
    assert len(prod.requests) == asked
    code_source._prepared.clear()
    _end_workers(_ODATA)
    afresh = await code_source.prepare(_ODATA, "odata", ours, saving.ctx)
    assert _rows(afresh, "Orders", {}) == before


class _SignIn:
    """A sign-in address that refuses every caller, keeping what it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        asked = self.asked

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 -- http.server's name
                self.rfile.read(int(self.headers["Content-Length"]))
                asked.append(self.path)
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def two_sign_ins():
    sign_ins = _SignIn(), _SignIn()
    yield sign_ins
    w.pool.stop_source(_POWERBI)
    for each in sign_ins:
        each.stop()


def _powerbi(at: _SignIn, secret: str) -> dict:
    return {
        "fabric_url": at.url,
        "auth": {
            "type": "oauth2_client_credentials",
            "token_url": f"{at.url}/token",
            "client_id": "app-id",
            "client_secret": secret,
        },
        "workspaces": ["11111111-2222-3333-4444-555555555555"],
        "activity_days": 1,
    }


def _signs_in(ready) -> None:
    """A read of the source, which signs in first and is refused."""
    export = ready.manifest.export("workspaces")
    with pytest.raises(w.CodeFailed):
        list(
            ready.worker().rows(
                export.name,
                "table",
                [],
                [],
                schema=schema_text(row_schema(ready.manifest, export)),
                takes=export.takes,
                context={"filters": [], "order_by": [], "limit": None, "columns": [], "keys": None},
            )
        )


async def test_a_worker_started_again_signs_in_at_its_own_environments_power_bi(
    saving,  # noqa: F811
    monkeypatch,
    two_sign_ins,
):
    org_vault(monkeypatch)
    monkeypatch.setenv("PROD_SECRET", "prod-secret")
    monkeypatch.setenv("DEV_SECRET", "dev-secret")
    prod, dev = two_sign_ins
    ours = await _environment(
        _POWERBI, "powerbi", _powerbi(prod, "${env:PROD_SECRET}"), prod.url, saving.ctx
    )
    ready = await code_source.prepare(_POWERBI, "powerbi", ours, saving.ctx)
    _signs_in(ready)
    assert prod.asked

    await _environment(_POWERBI, "powerbi", _powerbi(dev, "${env:DEV_SECRET}"), dev.url, saving.ctx)
    _end_workers(_POWERBI)
    asked = len(prod.asked)

    again = await code_source.prepare(_POWERBI, "powerbi", ours, saving.ctx)
    _signs_in(again)
    assert not dev.asked
    assert len(prod.asked) > asked
