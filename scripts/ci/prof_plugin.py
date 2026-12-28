# Copyright (c) 2026 SimpleIsHard LLC
# Canary: 3b87e8b3-03c7-4335-bcca-8a40e5336f6e
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""pytest plugin: cProfile each test's call; with PROF_SQL count SQL statements by text and caller."""

import collections
import cProfile
import os
import pstats
import sys
import time

import pytest

OUT = os.environ["PROF_OUT"]
SKIP = ("core/database.py", "/tests/", "jobs-msg", "site-packages")


def _who():
    f, out = sys._getframe(2), []
    while f is not None and len(out) < 5:
        name = f.f_code.co_filename
        if "/provisa/" in name and not any(s in name for s in SKIP):
            out.append(f"{name.split('/provisa/')[-1]}:{f.f_code.co_name}")
        f = f.f_back
    return " < ".join(out)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    import sqlalchemy as sa
    from sqlalchemy.engine import Engine

    n, spent, who = collections.Counter(), collections.Counter(), collections.Counter()

    def before(conn, cur, stmt, params, ctx, many):
        conn.info["t0"] = time.perf_counter()

    def after(conn, cur, stmt, params, ctx, many):
        k = " ".join(stmt.split())[:170]
        n[k] += 1
        spent[k] += time.perf_counter() - conn.info["t0"]
        who[_who()] += 1

    sql = bool(os.environ.get("PROF_SQL"))
    if sql:
        sa.event.listen(Engine, "before_cursor_execute", before)
        sa.event.listen(Engine, "after_cursor_execute", after)
    p = cProfile.Profile()
    t = time.perf_counter()
    if not sql:
        p.enable()
    yield
    if not sql:
        p.disable()
    took = time.perf_counter() - t
    if sql:
        sa.event.remove(Engine, "before_cursor_execute", before)
        sa.event.remove(Engine, "after_cursor_execute", after)
    with open(OUT, "a") as f:
        f.write(f"\n##### {item.nodeid} {took:.1f}s; {sum(n.values())} statements ")
        f.write(f"{sum(spent.values()):.1f}s\n")
        for k, c in n.most_common(30):
            f.write(f"{c:6d} {spent[k]:6.2f}s {k}\n")
        f.write("-- by caller\n")
        for k, c in who.most_common(50):
            f.write(f"{c:6d} {k}\n")
        if not sql:
            s = pstats.Stats(p, stream=f)
            s.sort_stats("cumtime").print_stats("provisa/", 120)
            s.sort_stats("tottime").print_stats(50)
