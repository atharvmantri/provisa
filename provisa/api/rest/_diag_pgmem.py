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
        time.sleep(5)


threading.Thread(target=_watch, daemon=True, name="diag-pgmem").start()
