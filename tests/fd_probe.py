# Copyright (c) 2026 SimpleIsHard LLC
# Canary: 0cb8930c-8672-4294-8239-a012b5b571d9
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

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
_FIRST: dict[str, str] = {}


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
    if target.startswith("/home/runner/work/provisa/provisa/"):
        rest = target.split("/")[6:]
        head = "/".join(rest[:5]) if rest[:1] == [".venv"] else "/".join(rest[:3])
        suffix = "so" if ".so" in rest[-1] else rest[-1].rsplit(".", 1)[-1]
        return f"repo:{head}/*.{suffix}"
    return "file:" + "/".join(target.split("/")[:6])


def _socket_labels(fds: set[int]) -> dict[int, str]:
    out = {}
    for c in psutil.Process().net_connections(kind="all"):
        if c.fd in fds:
            r = c.raddr.port if c.raddr and hasattr(c.raddr, "port") else c.raddr
            l_ = c.laddr.port if c.laddr and hasattr(c.laddr, "port") else c.laddr
            out[c.fd] = f"socket {c.status} r={r}" if r else f"socket {c.status} l={l_}"
    return out


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    before = _snap()
    yield
    after = _snap()
    module = item.nodeid.split("::")[0]
    new = {fd for fd, target in after.items() if before.get(fd) != target}
    labels = _socket_labels({fd for fd in new if after[fd].startswith("socket:")}) if new else {}
    if len(new) > len([fd for fd, t in before.items() if after.get(fd) != t]):
        _FIRST.setdefault(module, item.nodeid)
    for fd in new:
        _PER_MODULE[module][labels.get(fd) or _kind(after[fd])] += 1
    for fd, target in before.items():
        if after.get(fd) != target:
            _PER_MODULE[module][_kind(target)] -= 1
            if target.startswith("socket:"):
                _PER_MODULE[module]["socket closed"] += 1


def _final() -> dict:
    fds = _snap()
    labels = _socket_labels({fd for fd, t in fds.items() if t.startswith("socket:")})
    kinds = Counter(labels.get(fd) or _kind(t) for fd, t in fds.items())
    socks: Counter = Counter()
    try:
        for c in psutil.Process().net_connections(kind="all"):
            laddr = c.laddr.port if c.laddr and hasattr(c.laddr, "port") else c.laddr
            raddr = c.raddr.port if c.raddr and hasattr(c.raddr, "port") else c.raddr
            socks[f"{c.status} l={laddr} r={raddr}"] += 1
    except Exception as exc:  # diagnostic only
        socks[f"error {exc}"] += 1
    grown = sorted(
        (
            (sum(v for k, v in c.items() if k != "socket closed"), m, dict(+c), _FIRST.get(m))
            for m, c in _PER_MODULE.items()
        ),
        reverse=True,
    )
    import sys

    loops: dict[str, int] = {}
    held = sys.modules.get("provisa.core.connection_loop")
    if held is not None:
        loops = {"live": len(held.live_loops()), "idle": held.LOOP_POOL.idle_count()}
    samples = sorted(t for t in fds.values() if t.startswith("/home/runner/work"))[::25]
    return {
        "loops": loops,
        "samples": samples,
        "pid": os.getpid(),
        "total": len(fds),
        "kinds": dict(kinds.most_common(30)),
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
