# Copyright (c) 2026 Kenneth Stott
# Canary: 0d5a7c1e-3b92-4f68-8e47-b6c1f29a7d53
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A stream that holds its RPC's connection loop closes its source when it is dropped, whichever
thread drops it (REQ-1882, REQ-1905): the collector runs on any thread, one already inside an
event loop included, where no other loop can run."""

# Requirements: REQ-1882, REQ-1905

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from provisa.core.connection_loop import connection_loop, current_connection_loop
from provisa.core.rpc_loop import LoopHeldBatches, hold_loop_for_stream, run_rpc


def _pulled_once(closed: threading.Event) -> list[LoopHeldBatches]:
    """A stream opened by an RPC, one batch into its source, on the RPC's own thread."""
    held: list[LoopHeldBatches] = []

    def body() -> LoopHeldBatches:
        run = current_connection_loop().run

        async def close() -> None:
            closed.set()

        def batches() -> Iterator[int]:
            try:
                yield 1
                yield 2
            finally:
                run(close())

        return hold_loop_for_stream(batches())

    def rpc() -> None:
        stream = run_rpc(body)
        assert next(stream) == 1
        held.append(stream)

    thread = threading.Thread(target=rpc)
    thread.start()
    thread.join(timeout=30)
    assert held
    return held


async def _drop(held: list[LoopHeldBatches]) -> None:
    held.clear()


@pytest.mark.parametrize("where", ["no loop", "a bound loop", "a running loop"])
def test_a_dropped_stream_closes_its_source_on_whichever_thread_drops_it(where):
    closed = threading.Event()
    held = _pulled_once(closed)
    if where == "no loop":
        held.clear()
    else:
        with connection_loop() as cl:
            if where == "a bound loop":
                held.clear()
            else:
                cl.run(_drop(held))
    assert closed.wait(10)
