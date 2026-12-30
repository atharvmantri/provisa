import json
import os
import traceback

import pyarrow.flight as flight
import pytest

from tests.smoke.test_main_is_startable import Instance, instance  # noqa: F401


@pytest.mark.integration
@pytest.mark.isolated
def test_probe(instance: Instance):  # noqa: F811
    from provisa_client import ProvisaClient

    c = flight.connect(f"grpc://127.0.0.1:{instance.flight}")

    def ask(q, role="org_admin", **more):
        print("\n>>>", role, q, more)
        try:
            reader = c.do_get(
                flight.Ticket(json.dumps({"query": q, "role": role, **more}).encode())
            )
            n = 0
            shown = False
            print(reader.schema)
            for chunk in reader:
                if chunk.app_metadata is not None:
                    print("META", chunk.app_metadata.to_pybytes(), chunk.data.num_rows)
                n += chunk.data.num_rows
                if chunk.data.num_rows and not shown:
                    shown = True
                    for r in chunk.data.slice(0, 3).to_pylist():
                        print("ROW", r)
            print("ROWS", n)
        except Exception as e:
            print("ERR", type(e).__name__, str(e)[:700])

    P = "MATCH (p:PetStore:Pets)"
    ask(P + " RETURN p LIMIT 2")
    ask(
        P
        + " RETURN p.id AS id, p.name AS name, p.price AS price, p.breedName AS breed, p.status AS status"
    )
    ask(P + " RETURN p.name AS name LIMIT 2", role="pet_analyst")
    ask(P + " RETURN p.name AS name LIMIT 2", role="analyst")
    ask("MATCH (i:Inquiries)-[r:HAS_PETS]->(p:Pets) RETURN r LIMIT 1")
    ask("MATCH (i:Inquiries)-[r:HAS_PETS]->(p:Pets) RETURN i, r, p LIMIT 1")
    ask("MATCH path = (i:Inquiries)-[:HAS_PETS]->(p:Pets) RETURN path LIMIT 1")
    ask(
        "MATCH path = (i:Inquiries)-[:HAS_PETS]->(p:Pets) RETURN length(path) AS hops, path LIMIT 1"
    )
    ask(
        "MATCH (i:Inquiries)-[:HAS_PETS]->(p:Pets) RETURN p.name AS pet, collect(i.id) AS inquiries ORDER BY pet"
    )
    ask(
        "MATCH (i:Inquiries)-[:HAS_PETS]->(p:Pets) RETURN p.name AS pet, collect(i) AS inquiries ORDER BY pet LIMIT 1"
    )
    ask("MATCH (i:Inquiries) RETURN i LIMIT 1")
    ask("MATCH (i:Inquiries) RETURN i.id AS id, i.createdAt AS at, i.message AS m LIMIT 1")
    ask(
        P
        + " RETURN {name: p.name, n: 1} AS m, date('2026-01-02') AS d, datetime('2026-01-02T03:04:05Z') AS t, 1.5 AS f, true AS b, labels(p) AS l LIMIT 1"
    )
    W = P + " WHERE p.price < $max RETURN p.name AS name, p.price AS price ORDER BY price"
    ask(W, params={"max": 100})
    ask(W, variables={"max": 100})
    ask(P + " WHERE p.name IN $names RETURN p.name AS name", params={"names": ["Dog 1", "Cat 1"]})
    ask(P + " UNWIND range(1, 5000) AS i RETURN p.name AS name, i", role="pet_analyst")
    ask(P + " UNWIND range(1, 5000) AS i RETURN p.name AS name, i")
    ask("UNWIND range(1, 3) AS i RETURN i")
    ask("WITH 1 AS i RETURN i")
    ask(P + " RETURN p.nme AS name LIMIT 1")
    ask("MATCH (p:Nope) RETURN p")
    ask(P + " UNWIND range(1, 5000) AS i RETURN CASE WHEN i < 4990 THEN i ELSE 'x' END AS v")
    ask(P + " RETURN p.name AS name LIMIT 1", role="")
    client = ProvisaClient(instance.url, role="org_admin", flight_port=instance.flight)
    for f in (
        lambda: client.flight(P + " RETURN p.name AS name LIMIT 2"),
        lambda: client.flight_df(P + " RETURN p LIMIT 1"),
        lambda: client.flight(W, {"max": 100}),
        lambda: client.query(W, {"max": 100}),
        lambda: (
            ProvisaClient(instance.url, role="pet_analyst", flight_port=instance.flight)
            .flight(P + " UNWIND range(1, 5000) AS i RETURN i")
            .num_rows
        ),
    ):
        try:
            print("CLIENT", f())
        except Exception as e:
            print("CLIENT ERR", type(e).__name__, str(e)[:500])
    from IPython.core.interactiveshell import InteractiveShell

    os.environ.update(
        PROVISA_URL=instance.url, PROVISA_FLIGHT_PORT=str(instance.flight), PROVISA_ROLE="org_admin"
    )
    sh = InteractiveShell.instance()
    try:
        sh.run_line_magic("load_ext", "provisa_client.magics")
        print(
            "MAGIC",
            sh.run_cell_magic(
                "cypher", "pets", P + " RETURN p.name AS name, p.price AS price LIMIT 2"
            ),
        )
        print(type(sh.user_ns["pets"]))
    except Exception:
        traceback.print_exc()
    pytest.fail("the probe prints")
