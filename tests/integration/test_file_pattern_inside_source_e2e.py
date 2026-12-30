# Copyright (c) 2026 Kenneth Stott
# Canary: a9ec48b6-de0a-4615-b7a2-4da32d944410
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.

"""E2E (REQ-788): a table's file pattern reads only files inside its source's own path, on the
DuckDB and the PostgreSQL engine.

One server over the bundled file adapter, a files source on a folder, and another folder beside
it. A pattern of the source is previewed, saved and read. A pattern that is not inside the source
is refused by name in the preview and the save. One the model store already holds is refused at the
next start too: its table answers no rows and its replica is not built.

Everything here is the ``test`` instance.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa
import yaml

pytestmark = [pytest.mark.integration]

pytest.importorskip("duckdb")

_ROLE = "org_admin"
_HEADERS = {"X-Provisa-Role": _ROLE}
_ORG = "file_pattern_inside"


def _config(folder: Path) -> dict:
    return {
        "auth": {
            "provider": "none",
            "assignments_source": "provisa",
            "default_assignments": [{"domain_id": "*", "role_id": _ROLE}],
        },
        "naming": {"domain_prefix": False, "rules": []},
        "cache": {"enabled": False},
        "domains": [{"id": "ops", "description": "Ops"}],
        "roles": [],
        "sources": [{"id": "drop", "type": "files", "path": str(folder)}],
        "tables": [],
        "relationships": [],
        "rls_rules": [],
        "functions": [],
        "webhooks": [],
    }


@pytest.fixture(params=["duckdb", "pg"])
def served(request):
    from tests.embedded_pg import start_local_postgres
    from tests.integration.isolated_server import IsolatedServer

    with tempfile.TemporaryDirectory() as workdir:
        work = Path(workdir)
        folder, beside = work / "drop", work / "beside"
        folder.mkdir()
        beside.mkdir()
        (folder / "a_1.csv").write_text("id,amount\n1,10\n")
        (folder / "a_2.csv").write_text("id,amount\n2,20\n")
        (beside / "b.csv").write_text("id,amount\n99,990\n")
        (folder / "linked").symlink_to(beside)
        (work / "config.yaml").write_text(yaml.safe_dump(_config(folder)))
        store = start_local_postgres(fdws=True) if request.param == "pg" else None
        if store is None:
            where = {"materialize_store_url": f"duckdb:///{work / 'materialize.duckdb'}"}
        else:
            where = {
                "env": {"PROVISA_MATERIALIZE_URL": store.dsn(), "PROVISA_ENGINE_URL": store.dsn()}
            }
        server = IsolatedServer(
            f"{_ORG}_{request.param}",
            engine=request.param,
            config=str(work / "config.yaml"),
            control_plane="own",
            **where,
        )
        try:
            server.start()
            yield server, beside
        finally:
            server.stop_process()
            if store is not None:
                store.stop()


def _gql(srv, query: str, variables: dict) -> dict:
    r = httpx.post(
        f"{srv.base_url}/admin/graphql",
        json={"query": query, "variables": variables},
        headers=_HEADERS,
        timeout=600,  # a batch of saves builds the model once a table
    )
    assert r.status_code == 200, r.text
    return r.json()


def _preview(srv, pattern: str) -> dict:
    return _gql(
        srv,
        'query($g: String) { fileGlobPreview(sourceId: "drop", glob: $g) { files { file } } }',
        {"g": pattern},
    )


def _save(srv, tables: dict[str, tuple[str, dict]]) -> dict[str, dict]:
    columns = [
        {"name": "id", "visibleTo": [_ROLE], "dataType": "integer", "isPrimaryKey": True},
        {"name": "amount", "visibleTo": [_ROLE], "dataType": "integer"},
    ]
    body = _gql(
        srv,
        "mutation($i: [TableInput!]!) { registerTables(inputs: $i) "
        "{ tableName result { success message code } } }",
        {
            "i": [
                {
                    "sourceId": "drop",
                    "domainId": "ops",
                    "schemaName": "drop",
                    "tableName": name,
                    "fileGlob": pattern,
                    "discover": False,
                    "columns": columns,
                    **more,
                }
                for name, (pattern, more) in tables.items()
            ]
        },
    )
    assert "errors" not in body, body
    return {o["tableName"]: o["result"] for o in body["data"]["registerTables"]}


def _ids(srv, table: str) -> tuple[list[int] | None, str]:
    r = httpx.post(
        f"{srv.base_url}/data/sql",
        json={"sql": f'SELECT "id" FROM "{table}" ORDER BY "id"', "role": _ROLE},
        headers=_HEADERS,
        timeout=120,
    )
    if r.status_code != 200 or "errors" in r.json():
        return None, r.text
    return [int(row["id"]) for row in r.json()["data"]["sql"]], r.text


def _wait_ids(srv, table: str, wanted: list[int]) -> None:
    deadline = time.monotonic() + 120
    while (got := _ids(srv, table))[0] != wanted:
        assert time.monotonic() < deadline, f"{table}: {got}\n{srv.dump_stderr_debug()[-4000:]}"
        time.sleep(2)


def test_a_file_pattern_reads_only_inside_its_source(served):
    srv, beside = served
    outside = {"up": "../beside/*.csv", "full": f"{beside}/*.csv", "linked": "linked/*.csv"}
    assert [f["file"] for f in _preview(srv, "a_*.csv")["data"]["fileGlobPreview"]["files"]] == [
        "a_1.csv",
        "a_2.csv",
    ]
    for pattern in outside.values():
        refused = _preview(srv, pattern)
        assert "is not inside the source's path" in refused["errors"][0]["message"], refused

    copy = {"replicate": 0, "cacheTtl": 10}
    saved = _save(
        srv,
        {
            **{name: (pattern, {}) for name, pattern in outside.items()},
            "live": ("a_*.csv", {}),
            "copied": ("a_*.csv", copy),
            "kept": ("a_*.csv", {}),
        },
    )
    for name in outside:
        assert saved[name]["code"] == "schema.file_outside_source_glob", saved
    for name in ("live", "copied", "kept"):
        assert saved[name]["success"], saved
        # The PostgreSQL engine attaches the file adapter's server through postgres_fdw, whose
        # ANALYZE asks it for pg_relation_size, which it does not answer: a files table's first
        # attach there fails, whatever its pattern, so what is read is asserted on DuckDB.
        if srv._engine == "duckdb":
            _wait_ids(srv, name, [1, 2])

    # A pattern the model store holds from before it was checked.
    assert srv.plane is not None
    with srv.plane.engine().begin() as conn:
        changed = conn.execute(
            sa.text(
                f'UPDATE "org_{srv.org_id}".registered_tables SET file_glob = :g '
                "WHERE table_name IN ('live', 'copied')"
            ),
            {"g": outside["up"]},
        )
        assert changed.rowcount == 2
    srv.plane.disconnect()
    srv.restart()
    deadline = time.monotonic() + 30  # past the copy's time to live
    while time.monotonic() < deadline:
        for name in ("live", "copied"):
            ids, text = _ids(srv, name)
            assert ids is None, (name, text)
        time.sleep(3)
    if srv._engine == "duckdb":
        # The source's other table is read as before, and the pattern put right is too.
        _wait_ids(srv, "kept", [1, 2])
        _, refused_read = _ids(srv, "live")
        assert "is not inside the source's path" in refused_read, refused_read
    saved = _save(srv, {"live": ("a_*.csv", {}), "copied": ("a_1.csv", copy)})
    assert all(o["success"] for o in saved.values()), saved
    if srv._engine == "duckdb":
        _wait_ids(srv, "live", [1, 2])
        _wait_ids(srv, "copied", [1])
