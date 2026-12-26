# Copyright (c) 2026 SimpleIsHard LLC
# Canary: a348cb27-652f-436c-8b52-4b7f87132768
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""PROBE (not committed): where a row rule's save spends its time, idle and under six connections of reads."""

from __future__ import annotations

import collections
import json
import os
import threading
import time

import pytest

from tests.unit import test_http_cypher_adapter as cy
from tests.unit import test_http_graphql_adapter as g
from tests.unit.test_http_graphql_adapter import _connect, _send, _state, postgres  # noqa: F401
from tests.unit.test_http_sql_adapter import _role, _table

_COLS = {"id": "integer", "tag": "varchar", "amount": "numeric(12,3)", "owner": "varchar"}
_SEEN = ["org_admin", "analyst", "reader"]
_ROWS = (
    "CREATE TABLE public.marks (id integer PRIMARY KEY, tag text, amount numeric(12,3), owner text);"
    "INSERT INTO public.marks VALUES (1,'west',1.5,'ann'),(2,'east',-2,'ben'),(3,'north',0,'ann'),(4,'x',9,'cat')"
)
_REPORT: list[str] = []
ROUNDS = int(os.environ.get("PROBE_ROUNDS", "3"))


def _config():
    marks = {
        **_table("marks", _COLS),
        "columns": [
            {"name": n, "data_type": t, "visible_to": _SEEN, "is_primary_key": n == "id"}
            for n, t in _COLS.items()
        ],
    }
    return {
        "setup": ";".join((cy._MODEL["setup"], _ROWS)),
        "tables": (*cy._MODEL["tables"], marks),
        "relationships": list(cy._RELATIONSHIPS),
        "domains": [{"id": "sales", "description": "boot harness"}],
        "roles": [_role("masked"), _role("reader")],
    }


class _Boot(g.WorkerBoot):
    def __init__(self, *a, **k):
        k["app"] = "tests.probe_save_main:app"
        super().__init__(*a, **k)


def _probe(boot, reset=False):
    with _connect(boot) as sock:
        return json.loads(
            _send(sock, "GET", "/test/probe-save" + ("?reset=1" if reset else ""), b"", {}).body
        )


def _save(boot, rule):
    text = (
        'mutation { upsertRlsRule(input: {description: "P.", tableId: "marks", roleId: "reader", '
        f"filterExpr: {json.dumps(rule)}}}) {{ success message }} }}"
    )
    with _connect(boot) as sock:
        sock.settimeout(300)
        at = time.monotonic()
        answer = _send(
            sock,
            "POST",
            "/admin/graphql",
            json.dumps({"query": text}).encode(),
            {"X-Provisa-Role": "org_admin"},
        )
    assert json.loads(answer.body)["data"]["upsertRlsRule"]["success"], answer
    return round(time.monotonic() - at, 2)


_BODIES = {
    "cypher": (
        "/data/cypher",
        cy._sent("MATCH (m:Marks) RETURN m ORDER BY m.id", None, {}),
        lambda b: [row["m"]["properties"]["id"] for row in json.loads(b)["rows"]],
    ),
    "sql": (
        "/data/sql",
        json.dumps({"sql": "SELECT id FROM sales.marks ORDER BY id"}).encode(),
        None,
    ),
}


def _cpu(before, after, main_tid, names):
    out = collections.Counter()
    for k, v in after.items():
        name, tid = k.rsplit(":", 1)
        label = "MAIN" if int(tid) == main_tid else names.get(tid, name)
        out[label] += v - before.get(k, 0.0)
    return {k: round(v, 2) for k, v in out.most_common(8) if v > 0.05}


def _round(boot, label, reads, saves, capsys):
    stop, count, wrong = threading.Event(), collections.Counter(), []
    rule_now = {"rule": "id > 0"}
    want = {"id > 0": [1, 2, 3, 4], "id = 2": [2]}

    def run(path, body, ids_of):
        with _connect(boot) as sock:
            sock.settimeout(300)
            while not stop.is_set():
                before = dict(rule_now)
                answer = _send(sock, "POST", path, body, {"X-Provisa-Role": "reader"})
                after = dict(rule_now)
                count["reads"] += 1
                if answer.status != 200:
                    wrong.append(answer.status)
                elif (
                    ids_of
                    and before == after
                    and before["rule"]
                    and ids_of(answer.body) != want[before["rule"]]
                ):
                    wrong.append((before, ids_of(answer.body)))

    _save(boot, "id > 0")
    threads = [threading.Thread(target=run, args=_BODIES[reads]) for _ in range(6)] if reads else []
    for t in threads:
        t.start()
    time.sleep(3 if reads else 0)
    served0 = _state(boot)["served"]
    _probe(boot, reset=True)
    rows = []
    try:
        for n in range(saves):
            rule = ("id = 2", "id > 0")[n % 2]
            k0, r0 = _state(boot)["served"], count["reads"]
            p0 = _probe(boot, reset=True)
            rule_now.update(rule=None)
            took = _save(boot, rule)
            rule_now.update(rule=rule)
            p1 = _probe(boot)
            rows.append(
                {
                    "took": took,
                    "records": p1["records"],
                    "loop": p1["loop"],
                    "gil": p1["gil"],
                    "cpu": _cpu(p0["threads"], p1["threads"], p1["main_tid"], p1["names"]),
                    "settle": p1["settle"],
                    "frames": p1["frames"],
                    "kept": _state(boot)["served"] - k0,
                    "reads": count["reads"] - r0,
                }
            )
            time.sleep(0.7)
    finally:
        stop.set()
        for t in threads:
            t.join()
    if True:
        _REPORT.append(
            f"\n=== {label}: reads={count['reads']} kept={_state(boot)['served'] - served0} wrong={len(wrong)} {wrong[:2]} load={os.getloadavg()} cpus={os.cpu_count()}"
        )
        for r in rows:
            _REPORT.append(json.dumps(r))
    _REPORT.append(f"WRONG {wrong[:3]}")
    return [r["took"] for r in rows]


def test_where_a_save_goes(postgres, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(g, "WorkerBoot", _Boot)
    summaries = []
    for path in ("core", "fixed", "python"):
        env = (
            {"KEPT_READS_NO_CYPHER": "1"}
            if path == "python"
            else {"PROBE_FIX": "1"}
            if path == "fixed"
            else {}
        )
        with g._launched(postgres, f"provisa_probe_save_{path}", **_config(), env=env) as boot:
            _save(boot, "id > 0")
            summary = {"idle": _round(boot, f"{path} idle", None, 3, capsys)}
            summary["cypher"] = _round(boot, f"{path} cypher", "cypher", ROUNDS, capsys)
            if path != "python":
                summary["sql"] = _round(boot, f"{path} sql", "sql", ROUNDS, capsys)
            summaries.append(f"SUMMARY {path}: {summary}")
    pytest.fail("\n".join([*_REPORT, *summaries]), pytrace=False)
