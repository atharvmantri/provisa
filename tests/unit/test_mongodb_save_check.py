# Copyright (c) 2026 Kenneth Stott
# Canary: 5d0c8a61-3e7f-4b29-9a14-c6f2e8b07d53
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A MongoDB source saved where the bound engine reads it through its built-in code source (the
PostgreSQL engine) is refused at its save by name for what would stop its code being written;
on an engine reading it with a native connector of its own it is saved as it was (REQ-2489)."""

# Requirements: REQ-2489

from __future__ import annotations

import pytest

from provisa.codesource.builtin import Reached

pytestmark = pytest.mark.unit


async def _save(monkeypatch, attaches: bool, reached: Reached, mapping: dict):
    from provisa.api.admin._code_source_registration import record_code

    monkeypatch.setattr("provisa.codesource.attach.engine_attaches", lambda _state, _type: attaches)
    return await record_code("docs", "mongodb", mapping, None, base_url=None, reached=reached)


def _reached(host="mongo.local", port=27017, username=None, password=None) -> Reached:
    return Reached(host, port, "shop", username, password)


async def test_a_literal_password_is_refused_by_name_where_the_engine_attaches_it(monkeypatch):
    mapping: dict = {}
    refused = await _save(
        monkeypatch, True, _reached(username="reader", password="hunter2"), mapping
    )
    assert refused is not None and not refused.success
    assert refused.code == "codesource.credential_not_reference"
    assert "hunter2" not in refused.message
    assert mapping == {}


async def test_a_connection_string_given_a_port_is_refused_where_the_engine_attaches_it(
    monkeypatch,
):
    refused = await _save(monkeypatch, True, _reached(host="mongodb://a,b/", port=27017), {})
    assert refused is not None
    assert refused.code == "codesource.mongodb_connection_string_with_port"


async def test_a_referenced_password_is_saved_and_no_code_is_written(monkeypatch):
    mapping: dict = {}
    reached = _reached(username="reader", password="${secret:MONGO_PW}")
    assert await _save(monkeypatch, True, reached, mapping) is None
    assert mapping == {}  # written from its tables at the schema build, never at its save


async def test_a_literal_password_is_saved_as_it_was_on_an_engine_with_a_native_connector(
    monkeypatch,
):
    mapping: dict = {}
    reached = _reached(username="reader", password="hunter2")
    assert await _save(monkeypatch, False, reached, mapping) is None
    assert mapping == {}
