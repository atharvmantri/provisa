import faulthandler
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


if multiprocessing.parent_process() is not None:
    threading.Thread(target=_tick, daemon=True).start()
