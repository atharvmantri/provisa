# Copyright (c) 2026 SimpleIsHard LLC
# Canary: e3d3f469-2bd3-4b0c-8e06-523bc4fe40b6
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A stand-in for an organisation's vault in the store's own ``bound``: what a test's ``decrypted``
returns for each vault, none of it held to a host (REQ-2457)."""

from __future__ import annotations

from provisa.api.admin import _secret_hosts
from provisa.core import secret_hosts, secrets_store


def stand_in(monkeypatch, decrypted) -> None:
    async def held(admin_db, org_id, owner_id):
        return await decrypted(admin_db, org_id, owner_id), {}

    monkeypatch.setattr(secrets_store, "_decrypted", decrypted)
    monkeypatch.setattr(secrets_store, "_held", held)


def none_held(monkeypatch, *request_org) -> None:
    """No secret of the organisation is held to a host. ``request_org``: the admin plane and the
    organisation a request runs for, where the test makes requests."""

    async def listing(admin_db, org_id, *, owner_id):
        return []

    async def none_unrecorded(admin_db, org_id):
        return False

    monkeypatch.setattr(secrets_store, "listing", listing)
    monkeypatch.setattr(secret_hosts, "has_unrecorded", none_unrecorded)
    monkeypatch.setattr(_secret_hosts, "_recorded", set())  # else kept for every later test
    if request_org:
        monkeypatch.setattr(secrets_store, "request_org", lambda: request_org)
