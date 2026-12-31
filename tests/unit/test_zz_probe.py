"""Temporary measurement for main-red-960796-1; removed in the next commit."""

import cProfile
import gc
import io
import pstats
import time

import pytest
import sqlalchemy as sa

from provisa.api import demo_visits
from provisa.core import schema_admin


@pytest.mark.parametrize("n", range(24))
async def test_probe(control_plane, monkeypatch, n):
    out = []
    monkeypatch.setattr("provisa.api.admin.orgs_router._admin_pool", lambda: control_plane.platform)
    monkeypatch.setattr(demo_visits, "AT_MOST_S", 60.0)
    began = {}

    def seen(phase, info):
        if phase == "start":
            began["t"] = time.perf_counter()
        elif info["generation"] == 2:
            out.append(f"  gen2 gc {time.perf_counter() - began['t']:.3f}")

    with control_plane.engine().begin() as conn:
        conn.execute(sa.insert(schema_admin.orgs).values(id="sbxprobe", name="s"))
    gc.callbacks.append(seen)
    for i in range(3):
        profile = cProfile.Profile()
        t, c = time.perf_counter(), time.process_time()
        if n < 8 and i == 0:
            profile.enable()
        await demo_visits.record_open(f"sbx{i}", "sonnets", "hn")
        profile.disable()
        out.append(
            f"PROBE n={n} open {i} wall {time.perf_counter() - t:.3f} cpu {time.process_time() - c:.3f}"
        )
        if n < 8 and i == 0:
            text = io.StringIO()
            pstats.Stats(profile, stream=text).sort_stats("cumulative").print_stats(28)
            out.append(text.getvalue())
    pool = control_plane.platform
    monkeypatch.setattr("provisa.api.admin.orgs_router._admin_pool", lambda: pool)
    for i in range(3, 6):
        t = time.perf_counter()
        await demo_visits.record_open(f"sbx{i}", "sonnets", "hn")
        out.append(f"PROBE n={n} kept pool open {i} wall {time.perf_counter() - t:.3f}")
    t = time.perf_counter()
    gc.collect()
    out.append(f"PROBE full collect {time.perf_counter() - t:.3f} of {len(gc.get_objects())}")
    gc.callbacks.remove(seen)
    raise AssertionError("\n".join(out))
