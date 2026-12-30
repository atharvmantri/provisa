# Copyright (c) 2026 SimpleIsHard LLC
# Canary: bb2541dd-147a-45e4-9c75-03f9aae638b3
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

import json

import pyarrow.flight as flight
import pytest

from tests.smoke.test_main_is_startable import Instance, instance  # noqa: F401


@pytest.mark.integration
@pytest.mark.isolated
def test_probe(instance: Instance):  # noqa: F811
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

    M = "MATCH path = (i:Inquiries)-[r:HAS_PETS]->(p:Pets) RETURN "
    ask(M + "r, collect(i.id) AS ids LIMIT 1")
    ask(M + "p, collect(i.id) AS ids LIMIT 1")
    ask(M + "path, collect(i.id) AS ids LIMIT 1")
    ask(M + "p, r, path LIMIT 1")
    ask(M + "type(r) AS t, count(*) AS n")
    ask("MATCH (i:Inquiries)-[r:HAS_PETS]->(p:Pets) RETURN r, count(*) AS n LIMIT 1")
    pytest.fail("the probe prints")
