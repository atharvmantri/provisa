# Copyright (c) 2026 Kenneth Stott
# Canary: 7d3e1a58-90c4-4b2f-a6e1-5c8b0f2d94a7
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""The Greenplum test service is healthy only once a client on the host can connect.

datagrip/greenplum:6.8 boots by running install_and_start_gpdb.sh: gpinitsystem starts the master,
then the script opens pg_hba.conf to every host and restarts the cluster (gpstop, gpstart), then
runs /entrypoint.sh, then `tail -f /dev/null`. A healthcheck that asks the master over its socket
passes while gpinitsystem's first master is up, so a test could connect during the restart and be
dropped ("server closed the connection unexpectedly", integration run 52054923516). The check waits
for the start chain to reach its `tail` and asks over TCP, as the tests do."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "compose", ["docker-compose.test.yml", "demo/sources/greenplum/compose.yml"]
)
def test_greenplum_is_healthy_only_after_its_start_chain_finished(compose: str) -> None:
    service = yaml.safe_load((_ROOT / compose).read_text())["services"]["greenplum"]
    check = " ".join(service["healthcheck"]["test"])
    # The start chain's last step: the restart with the opened pg_hba.conf has finished.
    assert "grep -sqx tail /proc/[0-9]*/comm" in check
    # Asked over TCP, the path a client on the host takes, not the master's socket.
    assert "psql -h 127.0.0.1 -p 5432" in check
