import json

import pytest

from tests import bolt_graph as g
from tests.unit.test_http_graphql_adapter import _launched, _connect, _send, _state
from tests.unit.test_bolt_answer import postgres  # noqa: F401


@pytest.mark.parametrize("engine", ["duckdb", "pg", "pgcopy"])
def test_probe(postgres, engine):  # noqa: F811
    db = f"provisa_probe_{engine}"
    env = (
        {
            "PROVISA_ENGINE": "pg",
            "PROVISA_ENGINE_URL": postgres.dsn(db),
            "PROVISA_MATERIALIZE_URL": postgres.dsn(db),
        }
        if engine != "duckdb"
        else {"PROVISA_ENGINE": "duckdb"}
    )
    ts = g.tables("fares-pg")
    if engine == "pgcopy":
        ts = tuple({**t, "replicate": 0, "cache_ttl": 3600} for t in ts)
    from tests.unit.test_http_graphql_adapter import _TRIPS_TABLE

    lines = []
    with _launched(
        postgres,
        db,
        env=env,
        setup=_TRIPS_TABLE + ";" + g.SETUP,
        tables=ts,
        relationships=g.RELATIONSHIPS,
        federation_engine=engine[:2] if engine != "duckdb" else engine,
    ) as boot:
        for name, (q, vals) in g.STATEMENTS.items():
            for role in ("org_admin", "masked"):
                served = 0
                st = 0
                body = b""
                for v in g.turns(vals, 6):
                    b = _state(boot)["served"]
                    with _connect(boot) as s:
                        a = _send(
                            s,
                            "POST",
                            "/data/cypher",
                            json.dumps({"query": q, "params": v}).encode(),
                            {"X-Provisa-Role": role},
                        )
                    st = a.status
                    body = a.body
                    served += _state(boot)["served"] > b
                s = _state(boot)
                lines.append(
                    f"{engine} {name} {role} {st} served={served} why={s['why']} {body[:300] if st != 200 else body[:80]}"
                )
        lines.append(str(_state(boot)))
    raise AssertionError("PROBE\n" + "\n".join(lines))
