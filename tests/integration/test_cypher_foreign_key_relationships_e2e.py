# Copyright (c) 2026 Kenneth Stott
# Canary: 8d1b5f27-6e3c-4a90-b7f4-19c2e05da8b6
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Integration: a Cypher write of a relationship a foreign key gives, over HTTP and Bolt, on
PostgreSQL and on SQLite (REQ-665, amended 2026-12-29): what could update the model does, by the
governed UPDATE of the key; otherwise it goes into the session, and the answer says why.

Every assertion on what was written is on the rows at the source, read directly."""

# Requirements: REQ-038, REQ-041, REQ-665, REQ-2074, REQ-2176

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from tests.helpers import config_write_grants
from tests.integration.worker_boot_harness import WorkerBoot, _config

pytestmark = [pytest.mark.integration]

_PG_HOST = os.environ.get("PG_HOST", "localhost")
_PG_PORT = int(os.environ.get("PG_PORT", "5432"))
_WRITER = "key_writer"
#: Reads what the writer reads and writes nothing.
_READER = "key_reader"
#: Writes as the writer does, and reads the key through a mask.
_MASKED = "key_masked"
#: Writes as the writer does, and is not served the key.
_BLIND = "key_blind"
_ROLES = (_WRITER, _READER, _MASKED, _BLIND)
_HELD = "the row holding the key already has another, or is not one this role may change"
_NOT_THE_ROLES = "this role may not write the key that relates them"
_PROPERTIES = "it has properties, which a key column does not hold"


def _table(source: str, schema: str, name: str, *columns: tuple[str, str], **of: Any) -> dict:
    keyed = "owner_id" if any(c == "owner_id" for c, _ in columns) else None
    return {
        "source_id": source,
        "domain_id": "sales",
        "schema": schema,
        "table": name,
        "columns": [
            {
                "name": c,
                "data_type": t,
                "visible_to": [r for r in _ROLES if not (c == keyed and r == _BLIND)],
                "is_primary_key": c == "id",
                "not_null": c in of.get("required", ("id",)),
                **(
                    {
                        "masks": [
                            {"to": [_WRITER, _READER], "mask": None},
                            {"mask": {"type": "constant", "value": 0}},
                        ]
                    }
                    if c == keyed
                    else {}
                ),
            }
            for c, t in columns
        ],
        "write_grants": config_write_grants([_WRITER, _MASKED, _BLIND], [c for c, _t in columns]),
    }


#: Each source's tables: its owners, its pets (the key may be empty) and its tags (it may not).
_NAMES = {
    "postgresql": ("owners", "pets", "tags"),
    "sqlite": ("keepers", "birds", "rings"),
}


def _tables(source: str, schema: str, kind: str) -> list[dict]:
    owners, pets, tags = _NAMES[kind]
    key = ("owner_id", "integer")
    return [
        _table(source, schema, owners, ("id", "integer"), ("name", "varchar")),
        _table(source, schema, pets, ("id", "integer"), ("name", "varchar"), key),
        _table(source, schema, tags, ("id", "integer"), key, required=("id", "owner_id")),
    ]


def _relationships(kind: str) -> list[dict]:
    owners, pets, tags = _NAMES[kind]
    return [
        {
            "id": f"{table}-owner",
            "source_table_id": table,
            "target_table_id": owners,
            "source_column": "owner_id",
            "target_column": "id",
            "cardinality": "many-to-one",
            "alias": alias,
        }
        for table, alias in ((pets, "OWNED_BY"), (tags, "WORN_BY"))
    ]


_READS = ["query_development", "full_results", "catalog_read"]


@pytest.fixture(scope="module")
def server() -> Iterator[Any]:
    with tempfile.TemporaryDirectory(prefix="provisa-keys-") as folder:
        path = Path(folder) / "birds.sqlite"
        boot = WorkerBoot(
            1, pg_host=_PG_HOST, pg_port=_PG_PORT, env={"PROVISA_REDIRECT_ENABLED": "false"}
        )
        base = _config(_PG_HOST, _PG_PORT, boot.database)
        boot._extra_config = {
            "sources": [*base["sources"], {"id": "birds-db", "type": "sqlite", "path": str(path)}],
            "tables": [
                *_tables("sales-pg", "public", "postgresql"),
                *_tables("birds-db", "main", "sqlite"),
            ],
            "relationships": [*_relationships("postgresql"), *_relationships("sqlite")],
            "roles": [
                {
                    "description": "Test role.",
                    "id": role,
                    "capabilities": _READS if role == _READER else [*_READS, "write"],
                    "parents": ["developer", "data_writer"],
                    "domain_access": ["*"],
                }
                for role in _ROLES
            ],
            # REQ-041: a row a role may not see is a row it may not write, nor relate.
            "rls_rules": [
                {
                    "description": "Test rule.",
                    "table_id": _NAMES[kind][1],
                    "role_id": _WRITER,
                    "filter": "name <> 'hidden'",
                }
                for kind in _NAMES
            ],
        }
        boot.create_database()
        boot.sqlite_path = path  # type: ignore[attr-defined]
        try:
            for kind in _NAMES:
                _at(boot, kind, *_ddl(kind))
            boot.start()
            boot.wait_all_ready(timeout=300)
            yield boot
        finally:
            boot.cleanup()


def _ddl(kind: str) -> list[str]:
    owners, pets, tags = _NAMES[kind]
    return [
        f"CREATE TABLE {owners} (id integer PRIMARY KEY, name text)",
        f"CREATE TABLE {pets} (id integer PRIMARY KEY, name text, owner_id integer)",
        f"CREATE TABLE {tags} (id integer PRIMARY KEY, owner_id integer NOT NULL)",
    ]


def _at(boot: Any, kind: str, *statements: str) -> list[tuple]:
    """``statements`` run at the source itself; the last one's rows, if it answers any."""
    if kind == "sqlite":
        with closing(sqlite3.connect(boot.sqlite_path, timeout=30)) as con:
            for statement in statements:
                rows = con.execute(statement).fetchall()
            con.commit()
            return rows
    engine = sa.create_engine(boot.url, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as conn:
            for statement in statements:
                done = conn.execute(sa.text(statement))
            return [tuple(r) for r in done] if done.returns_rows else []
    finally:
        engine.dispose()


class Source:
    """One source's tables, filled for one test, and the surface its statements go through."""

    def __init__(self, boot: Any, kind: str, surface: str) -> None:
        self.boot, self.kind, self.surface = boot, kind, surface
        self.owners, self.pets, self.tags = _NAMES[kind]
        self.labels = {
            "Owner": self.owners.capitalize(),
            "Pet": self.pets.capitalize(),
            "Tag": self.tags.capitalize(),
        }
        _at(
            boot,
            kind,
            *(f"DELETE FROM {t}" for t in _NAMES[kind]),
            f"INSERT INTO {self.owners} VALUES (1, 'ann'), (2, 'bo')",
            f"INSERT INTO {self.pets} VALUES (1, 'rex', 1), (2, 'tom', NULL), (3, 'hidden', NULL)",
            f"INSERT INTO {self.tags} VALUES (1, 1)",
        )
        for role in _ROLES:
            self.clear(role)

    def clear(self, role: str) -> None:
        status, _, answer = self._call("DELETE", "/data/cypher/session", role, None)
        assert status == 200, answer

    def _call(self, method: str, path: str, role: str, body: Any) -> tuple[int, Any, Any]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.boot.ports['http']}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-provisa-role": role},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, resp.headers, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, json.loads(exc.read().decode())

    def run(self, statement: str, role: str = _WRITER) -> tuple[list[dict], dict, list[str]]:
        """What the statement answers: its rows, its counters as Neo4j names them, and what the
        answer says beside them. A refusal is raised with its text."""
        for name, label in self.labels.items():
            statement = statement.replace(f":{name}", f":{label}")
        if self.surface == "bolt":
            return self._bolt(statement, role)
        status, headers, answer = self._call(
            "POST", "/data/cypher", role, {"query": statement, "params": {}}
        )
        if status != 200:
            raise AssertionError(json.dumps(answer))
        said = json.loads(headers["x-provisa-warnings"]) if "x-provisa-warnings" in headers else []
        counted = answer.get("counters", {})
        return answer["rows"], counted, [w["message"] for w in said if "kept" in w["code"]]

    def _bolt(self, statement: str, role: str) -> tuple[list[dict], dict, list[str]]:
        from neo4j import GraphDatabase
        from neo4j.exceptions import Neo4jError

        uri = f"bolt://127.0.0.1:{self.boot.ports['bolt']}"
        with GraphDatabase.driver(uri, auth=(role, "")) as driver, driver.session() as session:
            try:
                result = session.run(statement)
                rows = [r.data() for r in result]
                summary = result.consume()
            except Neo4jError as exc:
                raise AssertionError(str(exc)) from exc
        counted = {k.replace("_", "-"): v for k, v in vars(summary.counters).items()}
        said = [n["description"] for n in summary.notifications or [] if "kept" in n["code"]]
        return rows, counted, said

    def owner(self, pet: int) -> Any:
        [(held,)] = _at(self.boot, self.kind, f"SELECT owner_id FROM {self.pets} WHERE id = {pet}")
        return held

    def read(self, pet: int, role: str = _WRITER) -> list[str]:
        rows, _, _ = self.run(
            f"MATCH (:Pet {{id: {pet}}})-[:OWNED_BY]->(o:Owner) RETURN o.name AS n", role
        )
        return sorted(r["n"] for r in rows)


@pytest.fixture(params=["http", "bolt"])
def surface(request) -> str:
    return request.param


@pytest.fixture(params=list(_NAMES))
def source(request, server, surface) -> Source:
    return Source(server, request.param, surface)


def _ends(pet: int, owner: int) -> str:
    return f"MATCH (p:Pet {{id: {pet}}}), (o:Owner {{id: {owner}}}) "


def _created(counted: dict) -> int:
    return counted.get("relationships-created", 0)


def _said(reason: str) -> list[str]:
    return [f"The relationship OWNED_BY was kept in the session only: {reason}"]


@pytest.mark.parametrize("verb", ["CREATE", "MERGE"])
def test_an_empty_key_is_set_and_then_left(source, verb):
    _, counted, said = source.run(f"{_ends(2, 2)}{verb} (p)-[:OWNED_BY]->(o)")
    assert (source.owner(2), _created(counted), said) == (2, 1, [])
    assert source.read(2) == ["bo"]
    # It points there already: no relationship is made, by either verb.
    _, counted, said = source.run(f"{_ends(2, 2)}{verb} (o)<-[:OWNED_BY]-(p)")
    assert (source.owner(2), _created(counted), said) == (2, 0, [])
    assert source.read(2) == ["bo"]


def test_a_key_that_points_elsewhere_is_kept_and_the_session_has_the_other(source):
    for created, reason in ((1, _said(_HELD)), (0, [])):  # the second MERGE matches it
        _, counted, said = source.run(f"{_ends(1, 2)}MERGE (p)-[:OWNED_BY]->(o)")
        assert (source.owner(1), _created(counted), said) == (1, created, reason)
    assert source.read(1) == ["ann", "bo"]
    # The session's alone: with the session cleared, the row points where it did.
    source.clear(_WRITER)
    assert source.read(1) == ["ann"]


def test_one_with_properties_is_the_sessions(source):
    rows, _, said = source.run(
        f"{_ends(2, 2)}CREATE (p)-[r:OWNED_BY {{since: 4}}]->(o) RETURN r.since AS n"
    )
    assert (rows, said) == ([{"n": 4}], _said(_PROPERTIES))
    assert source.owner(2) is None


def test_it_is_returned_by_its_own_statement(source):
    rows, _, _ = source.run(
        f"{_ends(2, 2)}CREATE (p)-[r:OWNED_BY]->(o) RETURN p.name AS p, type(r) AS t, o.name AS o"
    )
    assert rows == [{"p": "tom", "t": "OWNED_BY", "o": "bo"}]
    assert source.owner(2) == 2


def test_a_row_made_with_its_relationship_is_written_with_the_key(source):
    _, counted, said = source.run(
        "MATCH (o:Owner {id: 2}) CREATE (p:Pet {id: 7, name: 'new'})-[:OWNED_BY]->(o)"
    )
    assert (source.owner(7), said) == (2, [])
    assert (counted["nodes-created"], _created(counted)) == (1, 1)
    # Where the key may not be empty, that is the only way to make the row.
    source.run("MATCH (o:Owner {id: 2}) CREATE (:Tag {id: 7})-[:WORN_BY]->(o)")
    held = _at(source.boot, source.kind, f"SELECT id, owner_id FROM {source.tags} ORDER BY id")
    assert held == [(1, 1), (7, 2)]


def test_a_delete_empties_the_key_or_is_refused_by_name(source):
    _, counted, _ = source.run("MATCH (:Pet {id: 1})-[r:OWNED_BY]->(:Owner) DELETE r")
    assert (source.owner(1), counted["relationships-deleted"]) == (None, 1)
    assert source.read(1) == []
    with pytest.raises(AssertionError, match="WORN_BY relationship is the owner"):
        source.run("MATCH (:Tag)-[r:WORN_BY]->(:Owner) DELETE r")
    assert _at(source.boot, source.kind, f"SELECT id, owner_id FROM {source.tags}") == [(1, 1)]


def test_a_role_with_no_right_to_the_row_has_it_in_its_session(source):
    _, _, said = source.run(f"{_ends(2, 2)}CREATE (p)-[:OWNED_BY]->(o)", _READER)
    assert (source.owner(2), said) == (None, _said(_NOT_THE_ROLES))
    assert source.read(2, _READER) == ["bo"]
    source.clear(_READER)
    assert source.read(2, _READER) == []
    # A row the role's rule hides is no end.
    _, counted, said = source.run(f"{_ends(3, 2)}CREATE (p)-[:OWNED_BY]->(o)")
    assert (source.owner(3), _created(counted), said) == (None, 0, [])


@pytest.mark.parametrize("role", [_MASKED, _BLIND])
def test_a_role_that_does_not_read_the_key_is_told_nothing_of_it(source, role):
    # Points there, elsewhere, nowhere: one answer and one count, and nothing is written.
    answers = []
    for pet, owner in ((1, 1), (1, 2), (2, 2)):
        _, counted, said = source.run(f"{_ends(pet, owner)}CREATE (p)-[:OWNED_BY]->(o)", role)
        answers.append((counted, said))
    assert answers[0] == answers[1] == answers[2]
    assert answers[0][1] == _said(_NOT_THE_ROLES)
    assert (source.owner(1), source.owner(2)) == (1, None)


def test_a_wrong_write_is_still_an_error(source):
    with pytest.raises(AssertionError, match="(?i)colour"):
        source.run("MATCH (o:Owner {id: 2}) CREATE (:Pet {id: 8, colour: 'x'})-[:OWNED_BY]->(o)")
    assert _at(source.boot, source.kind, f"SELECT id FROM {source.pets} WHERE id = 8") == []


@pytest.mark.parametrize("kind", list(_NAMES))
def test_of_two_writers_at_once_one_sets_the_key(server, kind):
    source = Source(server, kind, "http")
    for _ in range(5):
        _at(server, kind, f"UPDATE {source.pets} SET owner_id = NULL WHERE id = 2")
        source.clear(_WRITER)

        def write(owner: int) -> list[str]:
            return source.run(f"{_ends(2, owner)}CREATE (p)-[:OWNED_BY]->(o)")[2]

        with ThreadPoolExecutor(2) as pool:
            said = dict(zip((1, 2), pool.map(write, (1, 2)), strict=True))
        # The one that set it says nothing; the other is told it is the session's.
        assert said == {o: [] if o == source.owner(2) else _said(_HELD) for o in (1, 2)}
