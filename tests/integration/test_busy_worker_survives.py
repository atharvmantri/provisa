# Copyright (c) 2026 SimpleIsHard LLC
# Canary: fe7faabe-8086-4810-8050-3b5e2df5ef26
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Integration: a worker that is busy keeps its connections, and one that is stuck is replaced, at
the limit the product ships (REQ-1900).

uvicorn's supervisor kills a worker that does not answer its ping in time. The launch waits as
``docker-compose.app.yml`` says to (tests/shipped_launch.py)."""

# Requirements: REQ-1900

from __future__ import annotations

import http.client
import json
import os
import signal
import time

import pytest

from tests.integration.worker_boot_harness import WorkerBoot
from tests.shipped_launch import worker_healthcheck_s

pytestmark = [pytest.mark.integration]

#: Longer than uvicorn's own 5 s, and than the 5.2 s a collection was seen to take.
_BUSY_S = 12


@pytest.fixture(scope="module")
def server():
    boot = WorkerBoot(
        2,
        pg_host=os.environ.get("PG_HOST", "localhost"),
        pg_port=int(os.environ.get("PG_PORT", "5432")),
        per_worker_http=True,
        app="tests.busy_worker_main:app",
    )
    boot.create_database()
    try:
        boot.start()
        boot.wait_all_ready()
        yield boot
    finally:
        boot.cleanup()


def _ask(connection: http.client.HTTPConnection, path: str) -> dict:
    connection.request("GET", path)
    answer = connection.getresponse()
    body = answer.read()
    assert answer.status == 200, body
    return json.loads(body)


def test_a_busy_worker_keeps_its_connections(server):
    workers = set(server.worker_pids())
    kept = [
        http.client.HTTPConnection("127.0.0.1", server.ports["http"], timeout=60) for _ in range(16)
    ]
    try:
        served = [_ask(c, "/test/hold?seconds=0")["pid"] for c in kept]
        assert set(served) == workers, "the connections reached one worker only"
        assert _ask(kept[0], f"/test/hold?seconds={_BUSY_S}")["pid"] == served[0]
        time.sleep(2)  # the supervisor asks each worker again
        # The same connections, each on the worker it was made to.
        assert [_ask(c, "/test/hold?seconds=0")["pid"] for c in kept] == served
    finally:
        for c in kept:
            c.close()
    assert set(server.worker_pids()) == workers
    assert "died" not in server.log_text()


def test_a_stuck_worker_is_replaced(server):
    workers = set(server.worker_pids())
    stuck = min(workers)
    os.kill(stuck, signal.SIGSTOP)  # answers nothing, and does not end
    limit = worker_healthcheck_s()
    began = time.monotonic()
    while f"Child process [{stuck}] died" not in server.log_text():
        assert time.monotonic() - began < limit + 30, "a stuck worker was left in place"
        time.sleep(1)
    assert time.monotonic() - began > limit - 10
    while len(server.ready_pids() - {stuck}) < 2:
        assert time.monotonic() - began < limit + 180, server.log_text()[-3000:]
        time.sleep(1)
    assert workers - {stuck} < set(server.worker_pids())
