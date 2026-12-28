"""DIAG r523-056364-1 (temporary): the runner's memory every 5 s."""

import logging
import threading
import time

import psutil

log = logging.getLogger(__name__)


def _watch() -> None:
    me = psutil.Process()
    while True:
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        top = sorted(
            psutil.process_iter(["name", "memory_info"]),
            key=lambda p: p.info["memory_info"].rss if p.info["memory_info"] else 0,
            reverse=True,
        )[:4]
        log.warning(
            "DIAG mem avail=%dMB used=%dMB swap=%dMB self=%dMB top=%s",
            vm.available >> 20,
            vm.used >> 20,
            swap.used >> 20,
            me.memory_info().rss >> 20,
            [
                (p.info["name"], p.info["memory_info"].rss >> 20)
                for p in top
                if p.info["memory_info"]
            ],
        )
        time.sleep(5)


threading.Thread(target=_watch, daemon=True, name="diag-mem").start()
