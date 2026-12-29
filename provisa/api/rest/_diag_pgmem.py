# Copyright (c) 2026 SimpleIsHard LLC
# Canary: 53a905a0-6e3f-48b2-a2ba-c6fdc6798504
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""DIAG open-as-query-pg-memory (temporary): which statement grows a control-plane backend.

Every 0.5 s: each PostgreSQL backend's private memory (RssAnon) and its pg_stat_activity row. One
that grew by 64 MB is written down, and its memory contexts are asked for (they go to the server
log). The server log holds every statement over 300 ms whole; it is copied beside the samples."""

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

import psutil
import psycopg2

log = logging.getLogger(__name__)


def _variants(sql):
    import sqlglot
    from sqlglot import exp

    def core(t):
        return t.find(exp.Subquery, bfs=True).this

    def fresh():
        t = sqlglot.parse_one(sql, read="postgres")
        return t, core(t)

    def tail(q):
        names = [j.alias_or_name for j in q.args["joins"]]
        i = names.index("__link0__via")
        return q.args["joins"][:i], q.args["joins"][i:]

    def bare(on):
        return (
            exp.and_(*[c.copy() for c in on.flatten() if not isinstance(c, exp.Exists)])
            if isinstance(on, exp.And)
            else on.copy()
        )

    out = {"A folded": sql}
    # C: matched arm (inner joins) UNION ALL the unmatched arm (one NOT EXISTS)
    t, q = fresh()
    head, link = tail(q)
    one = q.copy()
    h1, l1 = tail(one)
    for j in l1:
        j.set("side", None)
        j.set("kind", "INNER")
        j.set("on", bare(j.args["on"]))
    two = q.copy()
    h2, l2 = tail(two)
    linkset = {j.alias_or_name for j in l2}
    first = l2[0]
    two.set("joins", h2)
    two.set(
        "expressions",
        [
            exp.alias_(exp.cast(exp.null(), "int" if e.this.name == "id" else "text"), e.alias)
            if isinstance(e.this, exp.Column) and e.this.table in linkset
            else e
            for e in two.expressions
        ],
    )
    miss = exp.Not(
        this=exp.Exists(
            this=exp.select("1").from_(first.this.copy()).where(first.args["on"].copy())
        )
    )
    two = two.where(miss)
    one.set("distinct", None)
    two.set("distinct", None)
    u = exp.Subquery(
        this=exp.union(one, two, distinct=True),
        alias=exp.TableAlias(this=exp.to_identifier("_distinct_rows")),
    )
    held = t.find(exp.Subquery, bfs=True)
    assert held is not None
    held.replace(u)
    out["C two arms"] = t.sql("postgres")
    # D: the optional's parts joined among themselves, then left-joined once
    t, q = fresh()
    head, link = tail(q)
    body = link[0].this.copy()
    js = []
    for j in link[1:]:
        js.append(f"INNER JOIN {j.this.sql('postgres')} ON {bare(j.args['on']).sql('postgres')}")
    q.set("joins", head)
    marker = "'__D__' = '__D__'"
    q.set(
        "where",
        exp.Where(
            this=exp.and_(sqlglot.condition(marker, dialect="postgres"), q.args["where"].this)
        ),
    )
    s = t.sql("postgres")
    left = f"LEFT JOIN ({body.sql('postgres')} {' '.join(js)}) ON {bare(link[0].args['on']).sql('postgres')} WHERE "
    k = s.index("WHERE " + marker)
    out["D nested join"] = s[:k] + left + s[k + 6 :]
    # E: the link's joins right after the walk's end
    t, q = fresh()
    head, link = tail(q)
    q.set("joins", head[:2] + link + head[2:])
    out["E link first"] = t.sql("postgres")
    return out


def _explain(pid: int, sock: str) -> None:
    """Each distinct drawn SPARQL statement the server logged as slow, and other shapes of it."""
    out = Path(os.environ["RUNNER_TEMP"]) / "sampler"
    con = psycopg2.connect(host=sock, user="provisa", dbname="provisa")
    con.autocommit = True
    cur = con.cursor()
    cur.execute("SET log_min_duration_statement = -1; SET jit = off; SET statement_timeout = '90s'")
    done: set[str] = set()
    with open(out / f"pgexplain-{pid}.log", "a", buffering=1) as f:
        while True:
            time.sleep(5)
            text = Path(f"/proc/{pid}/fd/2").read_text(errors="replace")
            for m in re.finditer(
                r"duration: ([\d.]+) ms  statement: (SELECT CASE.*?)(?=^\d{4}-\d\d-\d\d )",
                text,
                re.S | re.M,
            ):
                sql = m.group(2).strip()
                if "__link0__via" not in sql or "_distinct_rows" not in sql or sql in done:
                    continue
                done.add(sql)
                f.write(f"##### logged {m.group(1)} ms, {len(sql)} chars\n")
                try:
                    shapes = _variants(sql)
                except Exception as e:
                    f.write(f"no variants: {e!r}\n")
                    shapes = {"A folded": sql}
                for name, one in shapes.items():
                    try:
                        cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + one)
                        plan = [r[0] for r in cur.fetchall()]
                        cur.execute(
                            "SELECT count(*), md5(string_agg(x::text, '|' ORDER BY x::text)) "
                            f"FROM ({one}) x"
                        )
                        f.write(f"=== {name}: {plan[-1]} {plan[-3:]} rows {cur.fetchone()}\n")
                        f.write("\n".join(plan) + "\n")
                    except psycopg2.Error as e:
                        f.write(f"=== {name}: {e}\n")


def _guarded_explain(pid: int, sock: str) -> None:
    try:
        _explain(pid, sock)
    except Exception:
        log.exception("DIAG explain stopped")


def _anon_mb(pid: int) -> int:
    m = re.search(r"RssAnon:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text())
    return int(m.group(1)) >> 10 if m else 0


def _postmasters() -> dict[int, str]:
    out = {}
    for p in psutil.process_iter(["name", "cmdline"]):
        cmd = p.info["cmdline"] or []
        if cmd and cmd[0].endswith("postgres") and "-D" in cmd and "-k" in cmd:
            out[p.pid] = cmd[cmd.index("-k") + 1]
    return out


def _run(pid: int, sock: str) -> None:
    out = Path(os.environ["RUNNER_TEMP"]) / "sampler"
    server_log = f"/proc/{pid}/fd/2"  # an unlinked file: read by the fd
    con = psycopg2.connect(host=sock, user="provisa", dbname="provisa")
    con.autocommit = True
    cur = con.cursor()
    for k, v in (("log_min_duration_statement", "300"), ("log_line_prefix", "'%m [%p] '")):
        cur.execute(f"ALTER SYSTEM SET {k} = {v}")
    cur.execute("SELECT pg_reload_conf()")
    cur.execute("SELECT version()")
    seen: dict[int, int] = {}
    asked: dict[int, float] = {}
    n = 0
    with open(out / f"pgdiag-{os.getpid()}-{pid}.log", "a", buffering=1) as f:
        f.write(f"{cur.fetchone()} log={server_log}\n")
        while True:
            cur.execute(
                "SELECT pid, state, now() - query_start, application_name, left(query, 300) "
                "FROM pg_stat_activity WHERE backend_type = 'client backend' "
                "AND pid <> pg_backend_pid()"
            )
            for bpid, state, age, app, query in cur.fetchall():
                try:
                    mb = _anon_mb(bpid)
                except FileNotFoundError:
                    continue
                if mb - seen.get(bpid, 0) >= 64 or seen.get(bpid, 0) - mb >= 64:
                    f.write(
                        f"{time.strftime('%H:%M:%S', time.gmtime())} pid={bpid} anon "
                        f"{seen.get(bpid, 0)}->{mb} {state} {age} {app} {query!r}\n"
                    )
                    seen[bpid] = mb
                    asked[bpid] = 0
                # once as it grew, once idle after
                if bpid in asked and (asked[bpid] == 0 or state == "idle"):
                    cur.execute("SELECT pg_log_backend_memory_contexts(%s)", (bpid,))
                    if state == "idle":
                        del asked[bpid]
                    else:
                        asked[bpid] = time.time()
            n += 1
            if n % 20 == 0:
                shutil.copyfile(server_log, out / f"pgserver-{pid}.log")
            time.sleep(0.5)


def _guarded(pid: int, sock: str) -> None:
    try:
        _run(pid, sock)
    except Exception:
        log.exception("DIAG pgmem stopped")


def _watch() -> None:
    seen: set[int] = set()
    while True:
        for pid, sock in _postmasters().items():
            if pid not in seen:
                seen.add(pid)
                threading.Thread(target=_guarded, args=(pid, sock), daemon=True).start()
                threading.Thread(target=_guarded_explain, args=(pid, sock), daemon=True).start()
        time.sleep(5)


threading.Thread(target=_watch, daemon=True, name="diag-pgmem").start()
