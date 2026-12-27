"""TEMPORARY diagnostic (job compiled-lane-open-descriptors): which test files leave descriptors
open in a test process. Removed before landing."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import psutil
import pytest

_PER_MODULE: dict[str, Counter] = defaultdict(Counter)
_REPORTS: list[dict] = []


def _snap() -> dict[int, str]:
    out = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            out[int(name)] = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            pass
    return out


def _kind(target: str) -> str:
    if target.startswith("socket:"):
        return "socket"
    if target.startswith("pipe:"):
        return "pipe"
    if target.startswith("anon_inode:"):
        return target
    return "file:" + "/".join(target.split("/")[:6])


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    before = _snap()
    yield
    after = _snap()
    module = item.nodeid.split("::")[0]
    for fd, target in after.items():
        if before.get(fd) != target:
            _PER_MODULE[module][_kind(target)] += 1
    for fd, target in before.items():
        if after.get(fd) != target:
            _PER_MODULE[module][_kind(target)] -= 1


def _final() -> dict:
    fds = _snap()
    kinds = Counter(_kind(t) for t in fds.values())
    socks: Counter = Counter()
    try:
        for c in psutil.Process().net_connections(kind="all"):
            laddr = c.laddr.port if c.laddr and hasattr(c.laddr, "port") else c.laddr
            raddr = c.raddr.port if c.raddr and hasattr(c.raddr, "port") else c.raddr
            socks[f"{c.status} l={laddr} r={raddr}"] += 1
    except Exception as exc:  # diagnostic only
        socks[f"error {exc}"] += 1
    grown = sorted(
        ((sum(v for v in c.values()), m, dict(+c)) for m, c in _PER_MODULE.items()),
        reverse=True,
    )
    return {
        "pid": os.getpid(),
        "total": len(fds),
        "kinds": dict(kinds.most_common(15)),
        "sockets": dict(socks.most_common(25)),
        "grown": [g for g in grown if g[0] > 0][:40],
    }


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):  # noqa: ARG001
    if "fd_probe" in getattr(node, "workeroutput", {}):
        _REPORTS.append(json.loads(node.workeroutput["fd_probe"]))


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput["fd_probe"] = json.dumps(_final())
        return
    for report in [*_REPORTS, _final()]:
        print("\nFD_PROBE " + json.dumps(report))
