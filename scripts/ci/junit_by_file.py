# Copyright (c) 2026 SimpleIsHard LLC
# Canary: c40bd8b0-3645-46c3-9ff0-85740ba633f7
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Temporary: seconds and tests per file of two junit files, before and after."""

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def read(path: str) -> dict[str, list[tuple[float, str]]]:
    out: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for c in ET.parse(path).getroot().iter("testcase"):
        out[c.get("classname", "")].append((float(c.get("time", 0)), c.get("name", "")))
    return out


before, after = read(sys.argv[1]), read(sys.argv[2])
for f in sorted(before.keys() | after.keys()):
    a, b = before.get(f, []), after.get(f, [])
    print(
        f"FILE {f}: {sum(t for t, _ in a):.0f} s in {len(a)} -> {sum(t for t, _ in b):.0f} s in "
        f"{len(b)}; same names: {sorted(n for _, n in a) == sorted(n for _, n in b)}"
    )
    for label, ts in (("before", a), ("after", b)):
        print("   ", label, [f"{t:.0f} {n[:60]}" for t, n in sorted(ts, reverse=True)[:14]])
