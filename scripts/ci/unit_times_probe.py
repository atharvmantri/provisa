# Copyright (c) 2026 SimpleIsHard LLC
# Canary: d5f6cda5-0713-44cd-9b43-6c717d03f2a9
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Temporary: per-file unit seconds of three days' runs, from their unit-junit artifacts."""

import json
import os
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO = os.environ["GITHUB_REPOSITORY"]
DAYS = ["2026-12-17", "2026-12-23", "2026-12-27..2026-12-28"]
WANT = 3


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def file_of(classname: str) -> str:
    parts = classname.split(".")
    for i, p in enumerate(parts):
        if p.startswith(("test_", "steps_")) or p.endswith("_test"):
            return "/".join(parts[: i + 1]) + ".py"
    return classname


def runs(day: str) -> list[dict]:
    listed = json.loads(
        gh(
            "run",
            "list",
            "-R",
            REPO,
            "--workflow",
            "unit-tests.yml",
            "--status",
            "completed",
            "--created",
            day,
            "--limit",
            "100",
            "--json",
            "databaseId,event,headBranch,conclusion,createdAt",
        )
    )
    picked = []
    listed.sort(key=lambda r: (r["conclusion"] != "success", r["headBranch"] != "main"))
    for r in listed:
        if len(picked) == WANT:
            break
        if r["conclusion"] not in ("success", "failure") or r["event"] == "pull_request":
            continue
        n = gh(
            "api",
            f"repos/{REPO}/actions/runs/{r['databaseId']}/artifacts?per_page=100",
            "-q",
            '[.artifacts[]|select(.name|startswith("unit-junit-"))|select(.expired|not)]|length',
        )
        if int(n) >= 10:
            picked.append({**r, "junits": int(n)})
    return picked


by_day: dict[str, dict[str, list[float]]] = {}
counts: dict[str, dict[str, int]] = {}
tests: dict[str, dict[str, list[tuple[float, str]]]] = {}
shards: dict[str, list] = {}
for day in DAYS:
    files: dict[str, list[float]] = defaultdict(list)
    for r in runs(day):
        d = Path(tempfile.mkdtemp())
        gh(
            "run",
            "download",
            str(r["databaseId"]),
            "-R",
            REPO,
            "--pattern",
            "unit-junit-*",
            "--dir",
            str(d),
        )
        total: dict[str, float] = defaultdict(float)
        each: dict[str, list[tuple[float, str]]] = defaultdict(list)
        where: dict[str, str] = {}
        walls = []
        for x in sorted(d.glob("*/unit-junit.xml")):
            root = ET.parse(x).getroot()
            walls.append(
                (x.parent.name[11:], round(float(next(root.iter("testsuite")).get("time", 0))))
            )
            for c in root.iter("testcase"):
                f = file_of(c.get("classname", ""))
                t = float(c.get("time", 0))
                total[f] += t
                each[f].append((t, c.get("name", "")))
                where[f] = x.parent.name[11:]
        for f, t in total.items():
            files[f].append(t)
        tests[day], counts[day] = each, {f: len(v) for f, v in each.items()}
        print(
            f"{day} run {r['databaseId']} {r['headBranch']} {r['conclusion']} {r['createdAt']} "
            f"sum {sum(total.values()):.0f} s, {len(total)} files, "
            f"{sum(map(len, each.values()))} tests, shard walls {walls}"
        )
    by_day[day] = files

med = {d: {f: statistics.median(t) for f, t in fs.items()} for d, fs in by_day.items()}
a, b, c = (med[d] for d in DAYS)
na, nb, nc = (counts[d] for d in DAYS)
every = set(a) | set(b) | set(c)
old = set(a) & set(c)
print(f"\nsums of medians: {sum(a.values()):.0f} {sum(b.values()):.0f} {sum(c.values()):.0f}")
print(
    f"files in both 12-17 and now: {len(old)}, {sum(a[f] for f in old):.0f} -> {sum(c[f] for f in old):.0f} s"
)
print(
    f"files only now: {len(set(c) - set(a))}, {sum(c[f] for f in set(c) - set(a)):.0f} s; gone: {len(set(a) - set(c))}, {sum(a[f] for f in set(a) - set(c)):.0f} s"
)
same = [f for f in old if na.get(f) == nc.get(f)]
print(
    f"same test count: {len(same)} files, {sum(a[f] for f in same):.0f} -> {sum(c[f] for f in same):.0f} s; "
    f"median ratio of those over 5 s: {statistics.median([c[f] / a[f] for f in same if a[f] > 5]):.2f}"
)


def line(f: str) -> str:
    return (
        f"{a.get(f, 0):7.0f} {b.get(f, 0):7.0f} {c.get(f, 0):7.0f}  "
        f"tests {na.get(f, 0)}/{nb.get(f, 0)}/{nc.get(f, 0)}  {f}"
    )


print("\n== top 60 now (12-17, 12-23, now)")
for f in sorted(c, key=c.get, reverse=True)[:60]:
    print(line(f))
print("\n== top 60 growth since 12-17")
for f in sorted(every, key=lambda f: a.get(f, 0) - c.get(f, 0))[:60]:
    print(line(f))
print("\n== bands now: files over N s, their sum")
for n in (300, 200, 100, 50, 20, 10, 5):
    big = [f for f in c if c[f] > n]
    print(
        n,
        len(big),
        round(sum(c[f] for f in big)),
        "| 12-17",
        len([f for f in a if a[f] > n]),
        round(sum(t for t in a.values() if t > n)),
    )

print("\n== every file over 4 s now or grown by 4 s (12-17, 12-23, now)")
for f in sorted(every, key=lambda f: -c.get(f, 0)):
    if c.get(f, 0) > 4 or c.get(f, 0) - a.get(f, 0) > 4:
        print(line(f))
print("\n== by function, files over 60 s and the adapters' own, newest run read")
for f in sorted(c, key=lambda f: -c[f]):
    if c[f] < 60 and "adapter" not in f:
        continue
    ts = tests[DAYS[2]].get(f, [])
    if not ts:
        continue
    by: dict[str, list[float]] = defaultdict(list)
    for t, n in ts:
        by[n.split("[")[0]].append(t)
    print(
        f"{f}: sum {sum(t for t, _ in ts):.0f} in {len(ts)} tests, "
        f"median {statistics.median(t for t, _ in ts):.2f}, "
        f"over 15 s: {[round(t) for t, _ in sorted(ts, reverse=True) if t > 15]}"
    )
    for n, v in sorted(by.items(), key=lambda kv: -sum(kv[1]))[: 30 if "_adapter" in f else 8]:
        print(
            f"    {sum(v):6.1f} in {len(v):3d}, median {statistics.median(v):5.2f}, "
            f"max {max(v):5.1f}  {n[:90]}"
        )
