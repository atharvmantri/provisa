# Copyright (c) 2026 Kenneth Stott
# Canary: 5e0c1d2a-9b7f-4c3e-8a61-0f2d4b6e8c19
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Probe: how many values SQL Server's driver binds to one statement (REQ-2168)."""

# Requirements: REQ-2168

from __future__ import annotations

import os

import pytest

from provisa.executor.pool import SourcePool

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.mark.requires_sqlserver
async def test_probe_sql_server_parameter_count():
    pool = SourcePool()
    await pool.add(
        source_id="probe",
        source_type="sqlserver",
        host="localhost",
        port=int(os.environ["SQLSERVER_PORT"]),
        database="master",
        user="sa",
        password="Provisa_2026!",
        made_at=0,
    )
    took = {}
    try:
        for count in range(2094, 2101):
            sql = (
                "SELECT 1 AS one WHERE 1 IN ("
                + ", ".join(f"${n}" for n in range(1, count + 1))
                + ")"
            )
            try:
                await pool.now("a probe").execute(
                    "probe", pool.bound("probe", sql, list(range(count)))
                )
                took[count] = "bound"
            except Exception as refused:  # noqa: BLE001 -- the probe records each answer
                took[count] = str(refused)[-80:]
    finally:
        await pool.close_all()
    assert took == {}, took
