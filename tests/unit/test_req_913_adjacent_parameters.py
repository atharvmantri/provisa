# Copyright (c) 2026 Kenneth Stott
# Canary: f6cce1ea-5905-4456-8116-1e8e55052119
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-913: PostgreSQL text has one tokenizer (provisa.pgcatalog_core.pg_text), so parameters
written side by side (``IN ($1,$2,$3)``, as psycopg writes ``IN (%s,%s,%s)``) are read as
PostgreSQL reads them by every reader of a statement: its parse, each check of its tokens, and a
code host's front end. A dollar quote's tag starts with no digit, so ``$1,$`` opens none."""

# Requirements: REQ-913, REQ-264, REQ-2100

from __future__ import annotations

import ast
import asyncio
import importlib
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest
from sqlglot.errors import ParseError

from provisa.api.data.sql_canvas import _first_statement
from provisa.codehost import front
from provisa.codesource import image_build
from provisa.compiler.clause_order import refuse_out_of_order
from provisa.compiler.params import _token_char_spans
from provisa.compiler.sql_rewrite import split_sql_statements
from provisa.core.domain_policy import refuse_reserved_names_in
from provisa.core.native_sql import split as split_native
from provisa.observability.system_statement import without_values
from provisa.pgcatalog_core import statements
from tests.unit.test_relations_after_lateral import (  # noqa: F401  # fixtures
    _WHOLE,
    database,
    in_org,
    source,
)
from tests.unit.test_sql_endpoint_governance import sql_client  # noqa: F401  # a fixture

_ROOT = Path(__file__).resolve().parents[2]


def _joined(count: int, cast: str = "") -> str:
    return ",".join(f"${n}{cast}" for n in range(1, count + 1))


#: Statements PostgreSQL takes, their dollar signs standing beside each other.
_WRITTEN = [
    *(f"SELECT id FROM t WHERE id IN ({_joined(n)}) ORDER BY id" for n in (2, 3, 10, 200)),
    "SELECT f($1,$2)",
    "SELECT $1::int,$2",
    f"SELECT id FROM t WHERE id IN ({_joined(200, '::int')})",
    "SELECT $$a$$,$1,$2",
    "SELECT $1,$$a$$,$2",
    "SELECT $tag$a$tag$,$1,$2",
    "SELECT $1,$2,$tag$ $1,$2; $tag$",
    "SELECT $t1$a$t1$,$1,$2",
    "SELECT $1,$_9$a$_9$,$2",
]


@pytest.fixture
def pgfront(monkeypatch):
    """pgfront as a host loads it: its directory first on the path."""
    monkeypatch.syspath_prepend(str(Path(front.__file__).parent))
    return importlib.import_module("pgfront")


def _numbered(written: list[str]) -> list[Any]:
    return [pytest.param(s, id=str(i)) for i, s in enumerate(written)]


@pytest.mark.parametrize("sql", _numbered(_WRITTEN))
def test_every_reader_of_a_statements_tokens_reads_parameters_beside_each_other(sql, pgfront):
    refuse_out_of_order(sql)
    refuse_reserved_names_in(sql)
    assert split_sql_statements(f"{sql};{sql}") == [sql, sql]
    assert pgfront.split(f"{sql};{sql}") == [sql, sql]
    assert _token_char_spans(sql) is not None
    start, end, _tokens = _first_statement(f"{sql};{sql}")
    assert (start, end) == (0, len(sql))
    assert statements.parse(sql) is not None


def test_a_catalog_statement_text_of_two_statements_keeps_both():
    tree = statements.parse("SELECT f($1,$2); SELECT $3,$4")
    assert [s.sql("postgres") for s in tree.expressions] == ["SELECT F($1, $2)", "SELECT $3, $4"]


def test_a_clause_out_of_order_is_still_refused_after_parameters():
    with pytest.raises(ParseError, match="ORDER BY cannot follow LIMIT"):
        refuse_out_of_order("SELECT a FROM t WHERE a IN ($1,$2) LIMIT 1 ORDER BY a")


def test_a_value_in_a_dollar_quote_beside_a_parameter_is_never_recorded():
    recorded = without_values("SELECT $t1$secret$t1$,$1,$2,'x'", "postgres")
    assert recorded == "SELECT ?,$?,$?,?"


@pytest.mark.parametrize("sql", ["SELECT $1a$x$1a$", "SELECT $a,$b,$a,$"])
def test_a_tag_postgresql_does_not_take_opens_no_dollar_quote(sql):
    """PostgreSQL refuses both: a tag starts with no digit and holds no comma."""
    from provisa.pgcatalog_core.pg_text import pg_tokens
    from sqlglot.tokens import TokenType

    assert TokenType.HEREDOC_STRING not in {t.token_type for t in pg_tokens(sql)}


# --------------------------------------------------------------------------- #
# What each client is answered                                                 #
# --------------------------------------------------------------------------- #

_PEOPLE = "SELECT p.id FROM public.people p WHERE "
#: A statement in PostgreSQL's own placeholders and its values.
_ASKED: list[tuple[str, list[Any]]] = [
    (f"{_PEOPLE}p.id IN ($1,$2)", [1, 2]),
    (f"{_PEOPLE}p.id IN ($1,$2,$3) ORDER BY p.id", [1, 2, 3]),
    (f"{_PEOPLE}p.id IN ({_joined(200)}) ORDER BY p.id", list(range(1, 201))),
    (f"{_PEOPLE}p.id IN ($1::int,$2) ORDER BY p.id", [3, 1]),
    (f"{_PEOPLE}p.note IN ($$n1$$,$1,$2)", ["a", "b"]),
    (f"{_PEOPLE}p.note IN ($1,$tag$n1$tag$,$2)", ["a", "b"]),
    (f"{_PEOPLE}p.note IN ($1,$2,$t1$n1$t1$)", ["a", "b"]),
]


def _by_postgresql(dsn: str) -> list[list[int]]:
    with psycopg.connect(dsn) as conn:
        cursor = psycopg.RawCursor(conn)
        return [[r[0] for r in cursor.execute(sql, given)] for sql, given in _ASKED]


_ROWS = [[1], [1, 3], [1, 3], [1, 3], [1], [1], [1]]


async def test_over_http(sql_client, source, database):  # noqa: F811
    kind, _state = source
    if kind == "postgresql":
        assert _by_postgresql(database.dsn) == _ROWS
    answered = []
    for sql, given in _ASKED:
        got = await sql_client.post(
            "/data/sql",
            json={"sql": sql, "role": _WHOLE, "params": given},
            headers={"x-provisa-role": _WHOLE},
        )
        assert got.status_code == 200, got.text
        (rows,) = got.json()["data"].values()
        answered.append([row["id"] for row in rows])
    assert answered == _ROWS


@pytest.fixture
def wire(source):  # noqa: F811
    """A pgwire server over ``source``: what a client connects to."""
    from tests.unit.pgwire.test_wire_protocol import _free_port, _make_server

    port = _free_port()
    server = _make_server(port)
    yield {"host": "127.0.0.1", "port": port, "user": _WHOLE, "password": "x"}
    server.shutdown()


@pytest.mark.parametrize("prepare", [True, False])
async def test_over_pgwire_with_psycopg(wire, prepare):
    def ask() -> tuple[list[list[int]], list[int]]:
        with psycopg.connect(**wire, dbname="provisa", autocommit=True) as conn:
            raw = psycopg.RawCursor(conn)
            numbered = [
                [r[0] for r in raw.execute(sql, given, prepare=prepare)] for sql, given in _ASKED
            ]
            # psycopg writes each %s as $n, with no space where the statement has none.
            written = conn.execute(
                f"{_PEOPLE}p.id IN (%s,%s,%s) ORDER BY p.id", (1, 2, 3), prepare=prepare
            )
            return numbered, [r[0] for r in written]

    assert await asyncio.to_thread(ask) == (_ROWS, [1, 3])


async def test_over_pgwire_with_asyncpg(wire):
    import asyncpg

    conn = await asyncpg.connect(**wire, database="provisa")
    try:
        answered = [[r[0] for r in await conn.fetch(sql, *given)] for sql, given in _ASKED]
    finally:
        await conn.close()
    assert answered == _ROWS


# --------------------------------------------------------------------------- #
# One tokenizer                                                                #
# --------------------------------------------------------------------------- #

#: Every call of a tokenizer in Provisa: PostgreSQL's own, the one for text whose dialect is
#: named, and the readers of another engine's SQL. Each other reader calls one of the first two.
_TOKENIZER_CALLS = {
    ("pgcatalog_core/pg_text.py", "ProvisaPostgresTokenizer(dialect=Postgres()).tokenize"),
    ("pgcatalog_core/pg_text.py", "ProvisaPostgresTokenizer"),
    ("transpiler/dialects.py", "Dialect.get_or_raise(dialect).tokenize"),
    ("executor/drivers/bigquery.py", "BigQuery().tokenize"),
    ("federation/clickhouse_quoting.py", "ClickHouse().tokenize"),
    ("transpiler/pg_forms_geometric.py", "Trino().tokenize"),
}


def _tokenizer_calls(source_text: str) -> set[str]:
    return {
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(source_text))
        if isinstance(node, ast.Call)
        and re.search(r"(^|\.)(tokenize|tokenizer|\w*Tokenizer)$", ast.unparse(node.func))
    }


def test_no_other_call_tokenizes_postgresql_text():
    package = _ROOT / "provisa"
    found = {
        (path.relative_to(package).as_posix(), call)
        for path in package.rglob("*.py")
        for call in _tokenizer_calls(path.read_text())
    }
    assert found == _TOKENIZER_CALLS


@pytest.mark.parametrize(
    "written",
    [
        "Postgres().tokenize(sql)",
        "sqlglot.tokenize(sql, read='postgres')",
        "tokenize(sql, read='postgres')",
        "Postgres.Tokenizer()",
        "Postgres().tokenizer()",
    ],
)
def test_the_guard_finds_each_way_to_call_a_tokenizer(written):
    assert _tokenizer_calls(written)


@pytest.mark.parametrize(
    ("module", "call"),
    [
        ("provisa.core.native_sql", "m.split('c', 'SELECT 1', 'postgres')"),
        ("provisa.observability.system_statement", "m.without_values('SELECT 1', 'postgres')"),
    ],
)
def test_a_reader_by_dialect_name_reads_by_provisas_dialect_whatever_was_imported(module, call):
    """In a process that has loaded nothing else, sqlglot's registry holds sqlglot's own."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import {module} as m; {call}\n"
            "from sqlglot.dialects.dialect import Dialect\n"
            "print(type(Dialect.get_or_raise('postgres').tokenizer()).__name__)",
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ProvisaPostgresTokenizer"


def test_a_native_command_beside_a_dollar_quote_is_split_as_postgresql_splits_it():
    text = "SELECT $t1$a;b$t1$,{{x}}; SELECT 2"
    assert len(split_native("c", text, "postgres")) == 2


def test_a_code_image_carries_the_tokenizer_and_the_sqlglot_it_is_written_for():
    """The tokenizer passes sqlglot's core its settings by name, so the image's sqlglot is
    Provisa's own version."""
    assert {"pgcatalog_core/dollar_quotes.py", "pgcatalog_core/pg_text.py"} <= set(
        image_build.PROTOCOL_MODULES
    )
    pinned = (Path(front.__file__).parent / "front_requirements.txt").read_text()
    found = re.search(r"^sqlglot==(\S+)", pinned, re.MULTILINE)
    assert found is not None
    assert found[1] == importlib.metadata.version("sqlglot")
