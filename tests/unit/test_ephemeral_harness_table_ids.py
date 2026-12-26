# Copyright (c) 2026 Kenneth Stott
# Canary: 7c3e9a41-5b2d-4f86-a0e7-19d4c8b6f235
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Two labels of the ephemeral harness's model never share a table id, whatever the process's
hash seed: the context keys each table's columns by its id, and two labels on one id read one
label's rows from the other's table (tests/unit/test_cypher_union_node_columns.py)."""

# Requirements: REQ-2167

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

_PROBE = (
    "from tests.unit.ephemeral_harness import model_node\n"
    "a = model_node('Person', {'id': 'integer'}).table_id\n"
    "b = model_node('Pet', {'id': 'integer'}).table_id\n"
    "again = model_node('Person', {'id': 'integer', 'name': 'text'}).table_id\n"
    "print(a != b, a == again)\n"
)


def test_two_labels_keep_their_own_table_ids_under_any_hash_seed():
    # 1868: the seed under which a hash of the label put Person and Pet on one id.
    for seed in ("0", "1868"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", _PROBE],
            cwd=_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.split() == ["True", "True"], (seed, out.stdout, out.stderr)
