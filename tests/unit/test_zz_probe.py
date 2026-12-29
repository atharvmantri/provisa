"""Temporary probe: what still waits after both requests returned, on a fresh server."""

from __future__ import annotations

import threading
import time

import pytest
import sqlalchemy as sa

from tests.unit import test_http_sql_adapter as t
from tests.unit.test_http_sql_adapter import postgres, secured  # noqa: F401

SQL = "SELECT id FROM sales.kinds ORDER BY id"
SEEN = sa.text(
    "SELECT pid, usename, application_name, state, wait_event_type, wait_event,"
    " extract(epoch from backend_start)::float8, extract(epoch from query_start)::float8, query"
    " FROM pg_stat_activity WHERE datname = current_database() AND query LIKE '%kinds%'"
    " AND query NOT LIKE '%pg_stat_activity%' AND query NOT LIKE 'LOCK%'"
)


@pytest.fixture(scope="module", params=range(4))
def fresh(request, postgres):  # noqa: F811
    yield from secured.__wrapped__(postgres)


@pytest.mark.parametrize("fresh", range(4), indirect=True)
def test_fresh(fresh):
    booted, left, first = time.time(), [], {}
    stop = threading.Event()
    eng = sa.create_engine(fresh.url, isolation_level="AUTOCOMMIT")

    def watch():
        with eng.connect() as c:
            while not stop.is_set():
                for r in c.execute(SEEN):
                    if "SELECT id FROM" not in r[8]:
                        first.setdefault((r[0], r[7]), tuple(r))
                time.sleep(0.02)

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        for n in range(16):
            if n % 2:  # what the attribute tests write before the time limit's test
                t._write(
                    fresh,
                    "INSERT INTO user_attributes (user_id, name, value) "
                    f"VALUES ('hurried{n}', 'team', '8')",
                )
            who = t._signed_in(fresh, f"hurried{n}", "brief")
            t._ask(fresh, SQL, role="brief", **who)
            time.sleep(n * 0.2)
            with t._locked(fresh, "kinds") as waiting:
                t0 = time.time()
                a = t._ask(fresh, SQL, role="brief", **who).status
                t1 = time.time()
                b = t._ask(fresh, SQL, role="brief", **who, **t._PYTHONS).status
                t2 = time.time()
                while waiting() and time.time() - t2 < 15:
                    time.sleep(0.05)
                if waiting():
                    with eng.connect() as c:
                        left.append((n, a, b, t0, t1, t2, [tuple(r) for r in c.execute(SEEN)]))
    finally:
        stop.set()
        watcher.join()
        for r in first.values():
            print("OTHER at", round(r[7] - booted, 2), r)
        for r in left:
            print("LEFT", r)
    print("ROUNDS", [(r[0], [q[8] for q in r[6]]) for r in left])
    raise AssertionError("shows what it saw")
