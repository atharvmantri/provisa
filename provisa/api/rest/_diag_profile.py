# Copyright (c) 2026 Kenneth Stott
# Canary: 00000000-0000-0000-0000-000000000000
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""DIAG r523-056364-1 (temporary): a phase's profile, logged when it takes over a second."""

import cProfile
import contextlib
import io
import logging
import pstats
import time
from collections.abc import Iterator

log = logging.getLogger(__name__)


@contextlib.contextmanager
def profiled(name: str) -> Iterator[None]:
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    try:
        prof.enable()
    except ValueError:  # another profile is running (a concurrent request): time it alone
        yield
        log.warning("DIAG unprofiled %s %.2fs", name, time.perf_counter() - t0)
        return
    try:
        yield
    finally:
        prof.disable()
        took = time.perf_counter() - t0
        if took > 1.0:
            out = io.StringIO()
            pstats.Stats(prof, stream=out).sort_stats("cumulative").print_stats(35)
            text = "\n".join(
                line
                for line in out.getvalue().splitlines()
                if "{" not in line or "built-in" in line
            )
            log.warning("DIAG profile %s %.2fs\n%s", name, took, text)
            out = io.StringIO()
            pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(20)
            log.warning("DIAG tottime %s\n%s", name, out.getvalue())
