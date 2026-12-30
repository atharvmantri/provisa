# Copyright (c) 2026 Kenneth Stott
# Canary: 52cda9c8-5883-4724-9de9-0e5e898edc42
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A credential goes to the host it was sent to, and not to the one that host points at.

httpx follows a redirect with the request's own headers and drops ``Authorization`` alone when the
host changes, so a key in a header of another name (``X-Api-Key``) would reach whatever host the
first one names. A client that follows redirects with a source's credential is built with
:func:`credential_hooks`. Which addresses carry the credential is the rule a next page is asked
for by (:func:`provisa.security.next_address.headers_for`).
"""

# Requirements: REQ-2457

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from provisa.security.next_address import headers_for

if TYPE_CHECKING:
    import httpx


def _left_behind(url: str, headers: Mapping[str, str], request: "httpx.Request") -> None:
    import httpx

    own = httpx.URL(url)
    if own.scheme == "http" and own.port is None and request.url.scheme == "https":
        # The same host asking for TLS: its headers go on, as httpx keeps Authorization there.
        own = own.copy_with(scheme="https")
    # The Host header, not the address: a sandbox org's request goes to its host's checked address.
    address = f"{request.url.scheme}://{request.headers['host']}"
    kept = headers_for(str(own), address, headers)
    for name in headers:
        if name not in kept:
            request.headers.pop(name, None)


def credential_hooks(
    url: str, headers: Mapping[str, str], checks: Mapping[str, list[Any]], *, sync: bool
) -> dict[str, list[Any]]:
    """The event hooks of a client that asks ``url`` with ``headers``: a request to another server
    (scheme, host or port, but for http raised to https) goes without them. ``checks``: the client's
    other hooks (``sandbox_egress.http_event_hooks``), run after, on the address as named."""

    def strip(request: "httpx.Request") -> None:
        _left_behind(url, headers, request)

    async def astrip(request: "httpx.Request") -> None:
        _left_behind(url, headers, request)

    return {**checks, "request": [strip if sync else astrip, *checks.get("request", [])]}
