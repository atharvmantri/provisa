# Copyright (c) 2026 Kenneth Stott
# Canary: 2f6f3f0e-6c1d-4f0b-9a55-7d0e4b8c1a92
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""One worker process of a server, for test_setup_sign_in_every_worker.py.

``python -m tests.unit.sign_in_worker <control plane URL>`` with PROVISA_CONFIG naming the config
file the workers share. It holds the application's own state, auth middleware and setup route, on
a real control plane. Only the model build is stood in for: it takes from the config file what the
build does for sign-in and nothing else. Each line read is one command, answered by one line."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from fastapi import FastAPI, Request


def _fail_build() -> None:
    raise RuntimeError("the build failed")


def main(url: str) -> None:
    from fastapi.testclient import TestClient

    import provisa.api.app as app_mod
    from provisa.api import setup_router
    from provisa.auth import access_watch, wiring
    from provisa.core.config_loader import read_config_with_includes
    from provisa.core.config_location import config_path
    from provisa.core.database import Database, create_engine_from_url
    from provisa.core.request_context import set_current_org

    state = app_mod.state
    state.org_id = "default"
    set_current_org("default")
    state.admin_db = Database(create_engine_from_url(url), name="admin")
    state._default_runtime().model_db = Database(
        create_engine_from_url(f"{url}?options=-csearch_path%3Dorg_default"),
        name="org-model",
        search_path="org_default",
    )
    builds: dict[str, Any] = {"fail": False, "fails to read": False, "applied": []}

    async def _build(path: str | None = None, *, apply: bool = True) -> None:
        try:
            from provisa.auth import sign_in_turned_on
        except ImportError:  # the product before it had one
            sign_in_turned_on = None  # type: ignore[assignment]
        turned_on = None
        if sign_in_turned_on is not None:
            turned_on = sign_in_turned_on.about_to_read_config(state.admin_db)
        if builds["fails to read"]:
            _fail_build()
        raw = read_config_with_includes(config_path())
        wiring.bind_auth_config(state, raw.get("auth"))
        if sign_in_turned_on is not None:
            sign_in_turned_on.config_read(state.admin_db, turned_on)
        builds["applied"].append(apply)
        if builds["fail"]:
            _fail_build()

    async def _seated(_user_id: str) -> None:
        return None

    app_mod._load_and_build = _build
    setup_router._seat_bootstrap_admin = _seated
    setup_router._name_local_mcp_principal = lambda *_a: None
    asyncio.run(_build())

    app = FastAPI()

    @app.get("/data/who")
    async def _who(request: Request) -> dict[str, Any]:
        return {"user": request.state.identity.user_id, "role": request.state.role}

    app.include_router(setup_router.router)
    wiring.wire_auth(app, None)
    client = TestClient(app, raise_server_exceptions=False)

    def _surface(ask: Any) -> str:
        try:
            return "signs in" if ask() else "open"
        except access_watch.Unconfirmed:
            return "refuses"
        except RuntimeError as exc:
            return f"error: {exc}"

    def _surfaces() -> dict[str, str]:
        from provisa.auth.bearer import auth_active
        from provisa.pgwire.server import trust_mode

        return {
            "bearer": _surface(lambda: auth_active(state, "flight")),
            "pgwire": _surface(lambda: not trust_mode(state)),
        }

    def _ask() -> dict[str, Any]:
        answer = client.get("/data/who", headers={"X-Provisa-Role": "org_admin"})
        return {"status": answer.status_code, "body": answer.json()}

    def _setup(fail: bool) -> dict[str, Any]:
        builds["fail"] = fail
        answer = client.post(
            "/setup/",
            json={
                "provider": "basic",
                "mode": "single",
                "admin_username": "root",
                "admin_password": "a-test-password",
            },
        )
        return {"status": answer.status_code}

    def _lose_control_plane() -> dict[str, Any]:
        import sqlalchemy.exc as sa_exc

        def _down(_self: Any, conn: Any, schemas: Any) -> None:
            raise sa_exc.OperationalError("SELECT", {}, Exception("the control plane is gone"))

        access_watch.AccessWatch._read = _down
        return {}

    def _config_check() -> dict[str, Any]:
        from provisa.api.model_reload import _take_up_sign_in

        builds["applied"].clear()
        asyncio.run(_take_up_sign_in())
        return {"signs_in": state.auth_config is not None, "builds_applied": builds["applied"]}

    def _build_that_reads_nothing() -> dict[str, Any]:
        builds["fails to read"] = True
        try:
            asyncio.run(_build())
        except RuntimeError as exc:
            return {"failed": str(exc)}
        finally:
            builds["fails to read"] = False
        return {}

    commands = {
        "build-that-reads-nothing": _build_that_reads_nothing,
        "ask": _ask,
        "surfaces": _surfaces,
        "setup": lambda: _setup(False),
        "setup-fails": lambda: _setup(True),
        "config-check": _config_check,
        "lose-control-plane": _lose_control_plane,
    }
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        print("ANSWER " + json.dumps(commands[line.strip()]()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
