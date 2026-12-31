import faulthandler
import gc
import multiprocessing
import os
import resource
import sys
import threading
import time

from tests.integration.both_listeners_main import app  # noqa: F401


def _tick():
    last = time.perf_counter()
    while True:
        faulthandler.dump_traceback_later(1.5, file=sys.stderr)
        time.sleep(0.02)
        now = time.perf_counter()
        if now - last > 0.5:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(
                f"GILGAP pid={os.getpid()} {now - last:.2f}s rss={rss:.1f}GB",
                file=sys.stderr,
                flush=True,
            )
        last = now


_at = [0.0]


def _gc(phase, info):
    if phase == "start":
        _at[0] = time.perf_counter()
    elif (took := time.perf_counter() - _at[0]) > 0.5:
        print(
            f"FULLGC pid={os.getpid()} gen{info['generation']} {took:.2f}s",
            file=sys.stderr,
            flush=True,
        )


gc.callbacks.append(_gc)

if multiprocessing.parent_process() is not None:
    threading.Thread(target=_tick, daemon=True).start()
