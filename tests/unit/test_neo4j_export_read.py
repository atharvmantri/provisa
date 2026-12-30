# Copyright (c) 2026 Kenneth Stott
# Canary: 5c0f7a92-1d3e-4b86-a4f7-92e60b1d8c35
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""An export to Neo4j of a query's whole answer, and of the caller's graph session, read on the
server as the caller: over a launched server and a stand-in for a Neo4j server, which says what it
was sent. tests/integration/test_neo4j_export_e2e.py runs them against Neo4j itself."""

# Requirements: REQ-713, REQ-2176

from __future__ import annotations

import base64
import json
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from tests.integration.worker_boot_harness import WorkerBoot
from tests.unit.test_http_graphql_adapter import (
    _connect,
    _launched,
    _send,
    postgres,  # noqa: F401 -- a fixture
)

_SETUP = """
CREATE TABLE public.trips (
    id integer PRIMARY KEY, meter bigint, picked_up timestamptz, dropped_off timestamp, day date,
    fare numeric(10, 2), distance double precision, shared boolean, zone text);
INSERT INTO public.trips
    SELECT n, n, NULL, NULL, DATE '2024-01-01', 1.5, n, true, 'z' || n
    FROM generate_series(1, 1200) AS n;
DELETE FROM public.orders;
INSERT INTO public.orders VALUES (1, 'east'), (2, 'west'), (3, 'north')
"""


class Neo4j:
    """A stand-in for a Neo4j server's HTTP transactional API: what it was sent, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, list[str]]] = []
        self.logins: set[str] = set()
        #: The statement it refuses, by a text in it; the seconds it takes over one.
        self.refuses: str | None = None
        self.takes = 0.0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                sent = json.loads(self.rfile.read(size)) if size else {"statements": []}
                said = [s["statement"] for s in sent["statements"]]
                outer.logins.add(self.headers["Authorization"])
                outer.calls.append((self.command, self.path, said))
                errors = []
                if outer.refuses is not None and any(outer.refuses in s for s in said):
                    errors = [{"code": "Neo.ClientError", "message": f"no {outer.refuses}"}]
                if said and "/tx/7" in self.path:
                    time.sleep(outer.takes)
                body = json.dumps(
                    # An address of its own: the login goes to the one the user gave alone.
                    {"commit": "http://elsewhere.invalid/db/neo4j/tx/7/commit", "errors": errors}
                ).encode()
                try:
                    self.send_response(201 if self.path.endswith("/tx") else 200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the export was cancelled while this was answered

            do_POST = do_DELETE = _answer

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    @property
    def data(self) -> list[str]:
        """What its transaction was sent."""
        return [s for _, path, said in self.calls if "/tx/7" in path for s in said]

    @property
    def paths(self) -> list[tuple[str, str]]:
        return [(method, path) for method, path, _ in self.calls]


@pytest.fixture
def neo4j():
    server = Neo4j()
    yield server
    server.close()


@pytest.fixture(scope="module")
def server(postgres):  # noqa: F811
    with _launched(
        postgres,
        "provisa_neo4j_read",
        env={"PROVISA_DEFAULT_ROW_LIMIT": "1000"},
        setup=_SETUP,
        relationships=[
            {
                "id": "trip-order",
                "source_table_id": "trips",
                "target_table_id": "orders",
                "source_column": "id",
                "target_column": "id",
                "cardinality": "many-to-one",
                "graphql_alias": "ordered",
            },
            # Each trip to every one of its day, which is every trip: 1,440,000 pairs.
            {
                "id": "trip-day",
                "source_table_id": "trips",
                "target_table_id": "trips",
                "source_column": "day",
                "target_column": "day",
                "cardinality": "one-to-many",
                "graphql_alias": "sameDay",
            },
        ],
    ) as boot:
        yield boot


def _sent(
    boot: WorkerBoot, path: str, body: dict[str, Any], role: str = "org_admin", method: str = "POST"
) -> tuple[int, Any]:
    with _connect(boot) as sock:
        answer = _send(sock, method, path, json.dumps(body).encode(), {"X-Provisa-Role": role})
    return answer.status, json.loads(answer.body) if answer.body else None


def _cypher(boot: WorkerBoot, query: str) -> list[dict[str, Any]]:
    status, document = _sent(boot, "/data/cypher", {"query": query})
    assert status == 200, document
    return document["rows"]


_LOGIN = {"username": "neo4j", "password": "s3cret-of-the-test"}


def _export(
    boot: WorkerBoot, neo4j: Neo4j, asked: dict[str, Any], role: str = "org_admin"
) -> tuple[int, Any]:
    return _sent(boot, "/data/neo4j-export", {**asked, **_LOGIN, "url": neo4j.url}, role)


def _query(query: str, **params: Any) -> dict[str, Any]:
    return {"read": "query", "query": query, "params": params}


@pytest.fixture
def session(server):
    """The graph session, empty before and after."""
    _sent(server, "/data/cypher/session", {}, method="DELETE")
    yield
    _sent(server, "/data/cypher/session", {}, method="DELETE")


def _merged(neo4j: Neo4j) -> dict[int, tuple[str, str]]:
    """Each node written, by its id: the labels it is found by, and what it is then given."""
    found = {}
    for said in neo4j.data:
        if node := re.match(r"MERGE \(n(\S*) \{_provisa_id: (-?\d+)\}\)(.*)", said, re.DOTALL):
            assert int(node[2]) not in found, "a node is written once"
            found[int(node[2])] = (node[1], node[3])
    return found


def _related(neo4j: Neo4j) -> list[str]:
    return [said for said in neo4j.data if said.startswith("MATCH")]


# --- a query, whole ------------------------------------------------------------------------------


def test_a_query_is_exported_whole_in_one_transaction(server, neo4j):
    status, said = _export(server, neo4j, _query("MATCH (n:Trips) RETURN n"))
    assert (status, said) == (200, {"imported": 1200, "errors": [], "kept_as_text": []})
    assert neo4j.paths == [
        ("POST", "/db/neo4j/tx/commit"),  # the index each node is looked up by
        ("POST", "/db/neo4j/tx"),
        *[("POST", "/db/neo4j/tx/7")] * 3,
        ("POST", "/db/neo4j/tx/7/commit"),
    ]
    assert [len(sent) for _, path, sent in neo4j.calls if path.endswith("/7")] == [500, 500, 200]
    assert len(_merged(neo4j)) == 1200
    login = base64.b64encode(f"{_LOGIN['username']}:{_LOGIN['password']}".encode()).decode()
    assert neo4j.logins == {f"Basic {login}"}


def test_a_relationship_brings_its_ends(server, neo4j):
    status, said = _export(server, neo4j, _query("MATCH (:Trips)-[r]->(:Orders) RETURN r"))
    assert (status, said["imported"]) == (200, 9), said
    assert len(_merged(neo4j)) == 6 and len(_related(neo4j)) == 3
    assert neo4j.calls[0][1] == "/db/neo4j/tx/commit", "the indexes are a transaction of their own"
    # Each end is found by the labels its node was written under.
    written = {f"{{_provisa_id: {i}}}": named for i, (named, _) in _merged(neo4j).items()}
    for said in _related(neo4j):
        ends = re.findall(r"\([ab](\S*) (\{_provisa_id: -?\d+\})\)", said)
        assert len(ends) == 2 and all(written[i].startswith(named) for named, i in ends), said


def test_a_path_and_a_parameter(server, neo4j):
    asked = _query("MATCH p = (t:Trips)-[]->(:Orders) WHERE t.id = $id RETURN p", id=2)
    status, said = _export(server, neo4j, asked)
    assert (status, said["imported"]) == (200, 3), said


@pytest.mark.parametrize(
    "query", ["MATCH (n:Orders) RETURN n;", "// all\nMATCH (n:Orders) RETURN n"]
)
def test_a_query_is_read_as_the_page_wrote_it(server, neo4j, query):
    status, said = _export(server, neo4j, _query(query))
    assert status == 200, said
    assert said["imported"] == 3


def test_several_statements_export_nothing(server, neo4j):
    asked = _query("MATCH (n:Orders) RETURN n; MATCH (n:Trips) RETURN n")
    status, said = _export(server, neo4j, asked)
    assert status == 400, said
    assert neo4j.calls == []


def test_the_script_holds_the_statements_the_server_is_sent(server, neo4j):
    asked = _query("MATCH (:Trips)-[r]->(:Orders) RETURN r")
    assert _export(server, neo4j, asked)[0] == 200
    status, said = _sent(server, "/data/neo4j-export/script", asked)
    assert status == 200 and said["kept_as_text"] == []
    for statement in neo4j.data:
        assert f"\n{statement};\n" in said["script"]


@pytest.mark.parametrize("path", ["/data/neo4j-export", "/data/neo4j-export/script"])
@pytest.mark.parametrize(
    ("query", "status", "code"),
    [
        ("MATCH (n:Trips) RETURN count(n) AS c", 400, "cypher.export_no_graph"),
        ("CALL db.labels()", 400, "cypher.export_no_graph"),
        ("MATCH (n:Trips) WHERE n.zone = 'none' RETURN n", 400, "cypher.export_empty"),
        ("CREATE (n:Kept {name: 'x'}) RETURN n", 400, "cypher.export_writes"),
        (
            "MATCH (a:Trips)-[]->(b:Trips) RETURN a, b",
            413,
            "cypher.export_over_limit",
        ),
    ],
)
def test_what_cannot_be_exported_is_refused_with_the_reason(
    server, neo4j, session, path, query, status, code
):
    asked = _query(query)
    if not path.endswith("script"):
        asked |= {**_LOGIN, "url": neo4j.url}
    got, said = _sent(server, path, asked)
    assert (got, said["code"]) == (status, code), said
    assert said["detail"]
    assert neo4j.calls == []
    held = _sent(server, "/data/cypher/session", {}, method="GET")[1]
    assert "Kept" not in json.dumps(held), "a refused statement ran"


def test_an_answer_a_row_limit_cut_exports_nothing(server, neo4j):
    asked = _query("MATCH (n:Trips) RETURN n")
    status, said = _export(server, neo4j, asked, role="masked")
    assert (status, said["code"]) == (413, "cypher.export_cut"), said
    assert neo4j.calls == []


def test_masks_and_row_rules_apply(server, neo4j):
    asked = _query("MATCH (n:Orders) RETURN n")
    assert _export(server, neo4j, asked, role="masked")[1]["imported"] == 1
    ((_, given),) = _merged(neo4j).values()
    assert '"***"' in given and "east" not in given
    neo4j.calls.clear()
    assert _export(server, neo4j, asked)[1]["imported"] == 3
    assert "east" in "".join(neo4j.data)


def test_a_hidden_column_is_not_exported(server, neo4j):
    asked = _query("MATCH (n:Orders) RETURN n")
    assert _export(server, neo4j, asked, role="reader")[1]["imported"] == 3
    assert "region" not in "".join(neo4j.data)


# --- the server that is written to ---------------------------------------------------------------


def test_a_statement_refused_part_way_leaves_nothing(server, neo4j):
    neo4j.refuses = '"z900"'
    asked = _query("MATCH (n:Trips) RETURN n ORDER BY n.id")
    status, said = _export(server, neo4j, asked)
    assert (status, said["code"]) == (502, "cypher.neo4j_rejected"), said
    assert neo4j.refuses in said["detail"]
    assert neo4j.paths[-1] == ("DELETE", "/db/neo4j/tx/7")
    assert not any(path.endswith("/7/commit") for _, path in neo4j.paths)


def test_a_client_that_leaves_ends_the_export_and_undoes_it(server, neo4j):
    neo4j.takes = 3.0
    body = {**_query("MATCH (n:Trips) RETURN n"), **_LOGIN, "url": neo4j.url}
    sent = json.dumps(body).encode()
    with socket.create_connection(("127.0.0.1", server.ports["http"]), timeout=60) as sock:
        sock.sendall(
            b"POST /data/neo4j-export HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Provisa-Role: org_admin\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(sent) + sent
        )
        _until(lambda: ("POST", "/db/neo4j/tx/7") in neo4j.paths)
    _until(lambda: ("DELETE", "/db/neo4j/tx/7") in neo4j.paths)
    assert not any(path.endswith("/7/commit") for _, path in neo4j.paths)


def _until(true) -> None:
    end = time.monotonic() + 60
    while not true():
        assert time.monotonic() < end, "it did not come to be within 60 seconds"
        time.sleep(0.05)


def test_the_password_is_in_no_log_and_in_no_refusal(server, neo4j):
    asked = {"read": "query", **_LOGIN}  # neither a query nor an address
    status, said = _sent(server, "/data/neo4j-export", asked)
    assert status == 422
    assert _LOGIN["password"] not in json.dumps(said)
    status, said = _sent(
        server,
        "/data/neo4j-export",
        {**_query("MATCH (n:Trips) RETURN n LIMIT 1"), **_LOGIN, "url": "http://127.0.0.1:1"},
    )
    assert (status, said["code"]) == (502, "cypher.neo4j_unreachable")
    assert _LOGIN["password"] not in json.dumps(said)
    assert _LOGIN["password"] not in server.log_text()


# --- the graph session ---------------------------------------------------------------------------


def test_an_empty_session_is_refused(server, neo4j, session):
    status, said = _export(server, neo4j, {"read": "session"})
    assert (status, said["code"]) == (400, "cypher.export_empty"), said
    assert neo4j.calls == []


def test_the_session_is_exported_with_the_model_nodes_it_touches(server, neo4j, session):
    for query in (
        "CREATE (:Gizmo:Extra {name: 'g'})-[:NEXT {n: 1}]->(:Gizmo {name: 'h'})",
        "CREATE ({name: 'bare'})",
        "MATCH (t:Trips) WHERE t.id = 1 SET t:Flagged",
        "MATCH (t:Trips) WHERE t.id = 2 SET t.note = 'noted'",
        "MATCH (o:Orders), (g:Gizmo {name: 'g'}) WHERE o.id = 3 CREATE (g)-[:ABOUT {w: 2}]->(o)",
    ):
        _cypher(server, query)
    status, said = _export(server, neo4j, {"read": "session"})
    assert (status, said["errors"]) == (200, []), said
    nodes = _merged(neo4j)
    by_text = {
        text: named + given
        for text in ('"g"', '"h"', '"bare"', '"z1"', '"z2"', '"north"')
        for named, given in nodes.values()
        if text in given
    }
    assert len(nodes) == len(by_text) == 6, nodes
    assert by_text['"g"'].startswith(":`Gizmo` SET n:`Extra`")
    assert by_text['"bare"'].startswith(" SET")
    # A model node is known by its own label, as an export of the model writes it.
    assert ":`Flagged`" in by_text['"z1"'] and not by_text['"z1"'].startswith(":`Flagged`")
    assert '"noted"' in by_text['"z2"']
    related = _related(neo4j)
    assert len(related) == 2, related
    assert sum(":`NEXT`" in r and "1" in r for r in related) == 1
    assert sum(":`ABOUT`" in r and "2" in r for r in related) == 1


def test_a_node_read_by_a_session_label_is_the_node_its_own_label_names(server, neo4j, session):
    _cypher(server, "MATCH (t:Trips) WHERE t.id = 1 SET t:Flagged")
    written = {}
    for label in ("Trips", "Flagged"):
        neo4j.calls.clear()
        asked = _query(f"MATCH (t:{label})-[r]->(:Orders) WHERE t.id = 1 RETURN t, r")
        status, said = _export(server, neo4j, asked)
        assert status == 200, said
        written[label] = {i: named for i, (named, _) in _merged(neo4j).items()}
        assert len(written[label]) == 2
        assert sum(":`Flagged`" in given for _, given in _merged(neo4j).values()) == 1
        (related,) = _related(neo4j)
        assert ":`Flagged`" not in related
    assert written["Flagged"] == written["Trips"]


def test_a_query_is_read_as_its_session_sees_it(server, neo4j, session):
    _cypher(server, "CREATE (:Gizmo {name: 'g'})")
    status, said = _export(server, neo4j, _query("MATCH (g:Gizmo) RETURN g"))
    assert (status, said["imported"]) == (200, 1), said
    ((named, _),) = _merged(neo4j).values()
    assert named == ":`Gizmo`"


def test_the_session_is_read_as_the_role(server, neo4j, session):
    _cypher(server, "MATCH (o:Orders) SET o:Flagged")
    status, said = _export(server, neo4j, {"read": "session"}, role="masked")
    assert (status, said["imported"]) == (200, 1), said
    assert "***" in "".join(neo4j.data) and "east" not in "".join(neo4j.data)
