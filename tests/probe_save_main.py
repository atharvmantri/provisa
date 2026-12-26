# Copyright (c) 2026 SimpleIsHard LLC
# Canary: cd931e4a-147a-4b64-b68b-650612929844
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""PROBE (not committed): kept_reads_main with measurements of where a save's time goes."""

from __future__ import annotations

import asyncio
import collections
import sys
import os
import threading
import time

from starlette.requests import Request
from starlette.responses import JSONResponse

import tests.kept_reads_main as base
from provisa.api import rebuild_trace

app = base.app

_lag = {"loop": [], "gil": []}
_records: list[dict] = []
_saves: list[dict] = []


_frames: collections.Counter = collections.Counter()
_me = [0]


def _where(frame) -> str:
    out = []
    while frame is not None and len(out) < 4:
        code = frame.f_code
        out.append(f"{code.co_filename.rsplit('/', 2)[-1]}:{code.co_qualname}:{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(out)


def _gil_sampler() -> None:
    _me[0] = threading.get_ident()
    n = 0
    while True:
        at = time.perf_counter()
        time.sleep(0.002)
        _lag["gil"].append(time.perf_counter() - at - 0.002)
        n += 1
        if False:
            names = {t.ident: t.name for t in threading.enumerate()}
            for ident, frame in sys._current_frames().items():
                name = names.get(ident, str(ident))
                if ident != _me[0] and (
                    name.startswith(("provisa-bg", "provisa-request")) or "audit" in name
                ):
                    _frames[(name.split("_")[0], _where(frame))] += 1


threading.Thread(target=_gil_sampler, daemon=True, name="probe-gil").start()

_finished = rebuild_trace.finished


def _kept_finished(record, *, slow_s):
    _records.append(
        {
            "cause": record.cause,
            "outcome": record.outcome,
            "waited": round(record.waited_s, 3),
            "took": round(record.took_s, 3),
            "phases": [(n, round(s, 3)) for n, s in record.phases],
            "cpu": getattr(record, "_probe_cpu", None),
            "at": time.time(),
        }
    )
    return _finished(record, slow_s=slow_s)


rebuild_trace.finished = _kept_finished

_phase = rebuild_trace.BuildRecord.phase


def _cpu_phase(self, name):
    now = time.thread_time()
    cpu = getattr(self, "_probe_cpu", None)
    if cpu is None:
        cpu = self._probe_cpu = []
    if cpu:
        cpu[-1][1] = round(now - cpu[-1][1], 3)
    cpu.append([name, now])
    return _phase(self, name)


rebuild_trace.BuildRecord.phase = _cpu_phase


from provisa.core import model_epochs  # noqa: E402

_moves: collections.Counter = collections.Counter()
_moved = model_epochs.moved


def _counted_moved() -> None:
    from provisa.api import app as _app

    try:
        building = _app.rebuild_in_progress()
    except Exception:  # noqa: BLE001
        building = None
    _moves[(building, _where(sys._getframe(1)))] += 1
    _moved()


model_epochs.moved = _counted_moved

if os.environ.get("PROBE_FIX") == "1":
    from provisa.api import model_reload as _mr

    _take = _mr._take_off_source

    async def _take_if_any(rt):
        from provisa.api.app import state as _state
        from provisa.federation.replica_address import off_source
        from provisa.federation.replica_routing import taken_off_source

        served = rt.served_model
        if not served.tables:
            return
        async with rt.model_db.acquire() as conn:
            lost = await taken_off_source(_state, conn, served.tables, served.replica_routes)
        if off_source(served.replica_routes, lost) is served.replica_routes:
            return
        rt.take_off_source(lost)

    _mr._take_off_source = _take_if_any


from provisa.api import http_graphql as _hg  # noqa: E402

_settle_cpu: collections.Counter = collections.Counter()
_builds = [0]
_building = rebuild_trace.building


@__import__("contextlib").contextmanager
def _counted_building(record):
    _builds[0] += 1
    try:
        with _building(record) as r:
            yield r
    finally:
        _builds[0] -= 1


rebuild_trace.building = _counted_building
_DEFER = os.environ.get("PROBE_DEFER") == "1"


def _timed_settle(self, state) -> None:
    from provisa.api.otel_setup import record_served
    from provisa.core import egress, source_indexes
    from provisa.observability import kept_plan_reasons

    if _DEFER and _builds[0]:
        _settle_cpu["deferred_ticks"] += 1
        return
    t = time.thread_time
    a = t()
    kept_plan_reasons.count(self.adapter.take_passes())
    b = t()
    for org_id, sent in self.adapter.take_egress().items():
        egress.report(org_id, sent)
    c = t()
    for org_id, source_id in self.adapter.take_answered():
        source_indexes.answered_in(state, org_id, source_id)
    d = t()
    lines = self.adapter.take_log()
    for ip, port, path, status in lines:
        _hg._access.info('%s - "%s %s HTTP/%s" %d', f"{ip}:{port}", "POST", path, "1.1", status)
    e = t()
    for name, why in self.adapter.take_cut():
        _hg.log.warning("GraphQL root %r failed part way: %s", name, why)
    traces = self.adapter.take_traces()
    f = t()
    for traced in traces:
        record_served(*traced)
    g_ = t()
    _settle_cpu["passes"] += b - a
    _settle_cpu["egress"] += c - b
    _settle_cpu["answered"] += d - c
    _settle_cpu["log"] += e - d
    _settle_cpu["log_n"] += len(lines)
    _settle_cpu["take_traces"] += f - e
    _settle_cpu["traces"] += g_ - f
    _settle_cpu["traces_n"] += len(traces)
    _settle_cpu["ticks"] += 1


class _CountLines(__import__("logging").Filter):
    def filter(self, record) -> bool:
        _settle_cpu["lines"] += 1
        if _builds[0]:
            _settle_cpu["lines_in_build"] += 1
        return True


__import__("logging").getLogger("uvicorn.access").addFilter(_CountLines())


async def _loop_sampler() -> None:
    while True:
        at = time.perf_counter()
        await asyncio.sleep(0.005)
        _lag["loop"].append(time.perf_counter() - at - 0.005)


def _stats(xs):
    if not xs:
        return {}
    s = sorted(xs)
    return {
        "n": len(s),
        "p50_ms": round(s[len(s) // 2] * 1000, 2),
        "p99_ms": round(s[int(len(s) * 0.99)] * 1000, 2),
        "max_ms": round(s[-1] * 1000, 2),
        "sum_s": round(sum(s), 2),
    }


def _threads() -> dict:
    out = {}
    if not os.path.isdir("/proc/self/task"):
        return out
    tick = os.sysconf("SC_CLK_TCK")
    for tid in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{tid}/stat") as f:
                stat = f.read()
            with open(f"/proc/self/task/{tid}/comm") as f:
                comm = f.read().strip()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2 :].split()
        out[f"{comm}:{tid}"] = (int(fields[11]) + int(fields[12])) / tick
    return out


_started = [False]


async def _probe(request: Request) -> JSONResponse:
    if not _started[0]:
        _started[0] = True
        base.asyncio.get_running_loop().create_task(_loop_sampler())
    out = {
        "loop": _stats(_lag["loop"]),
        "gil": _stats(_lag["gil"]),
        "records": list(_records),
        "threads": _threads(),
        "main_tid": threading.main_thread().native_id,
        "pid": os.getpid(),
        "frames": [[k[0], k[1], v] for k, v in _frames.most_common(40)],
        "settle": {k: round(v, 3) for k, v in _settle_cpu.items()},
        "moves": [[k[0], k[1], v] for k, v in _moves.most_common(20)],
        "names": {str(t.native_id): t.name for t in threading.enumerate()},
    }
    if request.query_params.get("switch"):
        sys.setswitchinterval(float(request.query_params["switch"]))
    out["switch"] = sys.getswitchinterval()
    if request.query_params.get("reset"):
        _lag["loop"].clear()
        _lag["gil"].clear()
        _records.clear()
        _frames.clear()
        _moves.clear()
        _settle_cpu.clear()
    return JSONResponse(out)


from starlette.routing import Route  # noqa: E402

base._OWN.routes.append(Route("/test/probe-save", _probe))
