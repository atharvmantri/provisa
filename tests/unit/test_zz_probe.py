import multiprocessing as mp
import os
import random
import threading
import time

import psutil
import sqlalchemy as sa

from tests.unit.test_http_sql_adapter import (  # noqa: F401
    _PYTHONS,
    _ask,
    _locked,
    _signed_in,
    _stays_kept,
    postgres,
    secured,
)

SQL = "SELECT id FROM sales.kinds ORDER BY id"
WAITING = sa.text(
    "select pid, usename, application_name, backend_type, state, wait_event, "
    "extract(epoch from backend_start)::float8, extract(epoch from query_start)::float8, query "
    "from pg_stat_activity where datname=current_database() and wait_event_type='Lock'"
)


def _burn(stop):
    while not stop.is_set():
        for _ in range(100000):
            pass


def test_hold(secured):  # noqa: F811
    who = _signed_in(secured, "hurried", "brief")
    _stays_kept(secured, SQL, role="brief", **who)
    seen = {}
    eng = sa.create_engine(secured.url)
    with _locked(secured, "kinds"), eng.connect() as c:
        t0, n = time.time(), 0
        while time.time() - t0 < 400:
            if n % 200 == 0:
                _ask(secured, SQL, role="brief", **who)
                _ask(secured, SQL, role="brief", **who, **_PYTHONS)
            n += 1
            c.rollback()
            for r in c.execute(WAITING):
                a = seen.setdefault((r[0], r[7]), [time.time() - t0, 0, tuple(r)])
                a[1] = time.time() - t0
            time.sleep(0.05)
    for a in sorted(seen.values(), key=lambda a: a[0]):
        print("ROW %.1f..%.1f" % (a[0], a[1]), a[2])
    assert not [a for a in seen.values() if a[1] - a[0] > 5]


def test_sweep(secured):  # noqa: F811
    who = _signed_in(secured, "hurried", "brief")
    _stays_kept(secured, SQL, role="brief", **who)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    ps = [ctx.Process(target=_burn, args=(stop,), daemon=True) for _ in range(2 * os.cpu_count())]
    for p in ps:
        p.start()
    eng = sa.create_engine(secured.url)
    left, rng, t_end, rounds = [], random.Random(7), time.time() + 1000, 0
    try:
        while time.time() < t_end and len(left) < 5:
            rounds += 1
            extra = rng.choice([{}, _PYTHONS])
            how = rng.choice(["plain", "sessions", "sessions", "postmaster"])
            pause, held = rng.uniform(0, 1.9), rng.uniform(0, 2.5)
            with _locked(secured, "kinds") as waiting, eng.connect() as c:
                t0, got = time.time(), []

                def one(extra=extra, got=got, t0=t0):
                    answer = _ask(secured, SQL, role="brief", **who, **extra)
                    got.append((answer.status, time.time() - t0))

                ths = [threading.Thread(target=one) for _ in range(rng.choice([1, 4]))]
                pids = [
                    r[0]
                    for r in c.execute(
                        sa.text(
                            "select pid from pg_stat_activity where datname=current_database() "
                            "and usename <> current_user"
                        )
                    )
                ]
                procs = [psutil.Process(p) for p in pids]
                if how == "postmaster":
                    procs = [psutil.Process(pids[0]).parent()]
                for t in ths:
                    t.start()
                if how != "plain":
                    time.sleep(pause)
                    for p in procs:
                        p.suspend()
                    time.sleep(held)
                    for p in procs:
                        p.resume()
                for t in ths:
                    t.join()
                time.sleep(0.3)
                end = time.time() + 15
                while waiting() and time.time() < end:
                    time.sleep(0.05)
                took = 15 - (end - time.time())
                if took > 3 or waiting():
                    c.rollback()
                    rows = [tuple(r) for r in c.execute(WAITING)]
                    print("LEFT", rounds, how, bool(extra), pause, held, took, got, t0, rows)
                    if rows:
                        left.append(rows)
    finally:
        stop.set()
        for p in ps:
            p.terminate()
    print("ROUNDS", rounds)
    log = secured.log_text()
    print("\n".join(x for x in log.splitlines()[-400:] if "INFO:" not in x)[-6000:])
    assert False, f"{len(left)} left of {rounds}"
