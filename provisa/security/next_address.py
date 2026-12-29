# Copyright (c) 2026 Kenneth Stott
# Canary: f2c687cf-0a62-4a4d-9288-89d1ce6fe4ca
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""An address a source's own answer gives: its next page, a started operation, an upload's place.

It is followed with the source's credential only when it is the source's own server: the same
scheme, host and port. Each address is compared with the source's own, never with the page before
it, so a page back at the source carries the credential again. The Rust worker's twin is
``Url::same_server`` (rust/connectors/src/url.rs).
"""

from __future__ import annotations

from collections.abc import Mapping

#: The headers a request says no secret in, which one to another server keeps.
_NO_SECRET = frozenset({"accept", "accept-encoding", "content-type", "user-agent"})
_PORTS = {"http": 80, "https": 443}


def same_server(source: str, address: str) -> bool:
    """Whether ``address`` is at ``source``'s own scheme, host and port, read as httpx, which
    makes the requests, reads them."""
    import httpx

    def server(url: httpx.URL) -> tuple[str, str, int | None]:
        return url.scheme, url.host, url.port or _PORTS.get(url.scheme)

    return server(httpx.URL(source)) == server(httpx.URL(address))


def headers_for(source: str, address: str, headers: Mapping[str, str]) -> dict[str, str]:
    """``headers``, those of a request to ``source``, as one to ``address`` carries them: whole at
    the source's own server, else only those that say no secret."""
    if same_server(source, address):
        return dict(headers)
    return {name: value for name, value in headers.items() if name.lower() in _NO_SECRET}
