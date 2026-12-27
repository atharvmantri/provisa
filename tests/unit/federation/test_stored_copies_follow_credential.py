# Copyright (c) 2026 Kenneth Stott
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.

"""REQ-1914: a stored copy of a source's rows is of the account the source is read as. Pointed at
another account -- another secret named for its password, its auth block or its code's secrets --
a landed copy is built again, and a materialized view built from the source is no longer taken
for its own rows."""

from __future__ import annotations

import pytest

from provisa.core.models import Source
from provisa.federation.replica_converge import _place, converge_replicas
from tests.unit.federation.test_replica_converge import model, plane  # noqa: F401

pytestmark = pytest.mark.unit

_A = {
    "password": "${secret:a}",
    "mapping": {
        "auth": {"type": "bearer", "token": "${secret:a}"},
        "secrets": {"API_KEY": "${secret:a_key}"},
    },
}


def _src(**kw) -> Source:
    fields = {
        "id": "src",
        "type": "postgresql",
        "host": "h",
        "port": 5432,
        "database": "d",
        "username": "a",
        **_A,
    }
    api_place = kw.pop("api_place", "a")
    source = Source(**{**fields, **kw})
    source.api_place = api_place
    return source


@pytest.mark.parametrize(
    "change",
    [
        {"password": "${secret:b}"},
        {"mapping": {**_A["mapping"], "auth": {"type": "bearer", "token": "${secret:b}"}}},
        {"mapping": {**_A["mapping"], "secrets": {"API_KEY": "${env:B_KEY}"}}},
        {"username": "b"},
        {"api_place": "b"},
    ],
    ids=["password", "mapping_auth", "code_secrets", "username", "api_sources_auth"],
)
async def test_landed_copy_rebuilt_for_another_credential(model, change):  # noqa: F811
    key = model.declare("orders", source=_src())
    await converge_replicas(model.state)
    await model.build(key)
    model.declare("orders", source=_src(**change))
    assert (await converge_replicas(model.state)).requested == [key]


async def test_landed_copy_of_an_unchanged_credential_is_not_rebuilt(model):  # noqa: F811
    key = model.declare("orders", source=_src())
    await converge_replicas(model.state)
    await model.build(key)
    model.declare("orders", source=_src())
    assert (await converge_replicas(model.state)).requested == []


def test_the_place_holds_no_value_written_for_a_credential():
    """A value typed in place of a reference is never part of the digest: two such values give one
    place, as a secret rotated under one name does."""
    one = _src(password="hunter22", mapping={"auth": {"type": "bearer", "token": "tok-1"}})
    two = _src(password="swordfish", mapping={"auth": {"type": "bearer", "token": "tok-2"}})
    assert _place(one) == _place(two)


def test_a_source_naming_no_secret_keeps_its_place():
    """The place of a source naming no secret is the digest it always had."""
    import hashlib
    import json

    from provisa.federation.replica_converge import _SOURCE_IDENTITY, _plain

    bare = _src(password="", mapping={}, api_place=None)
    identity = {name: _plain(getattr(bare, name, None)) for name in _SOURCE_IDENTITY}
    assert _place(bare) == hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
