# Copyright (c) 2026 Kenneth Stott
# Canary: 147f4479-ce33-4103-87b8-3316cb44cc23
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Calls to a Looker source's API 4.0 (REQ-2495), at the address and with the API key pair the
source was registered with: the key pair is exchanged at /login for an access token, held for the
life Looker states for it, as the OpenAPI source's own calls hold theirs
(``api_source.caller``)."""

# Requirements: REQ-2495

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from provisa.core.database import Connection

#: The brand a Looker source records (provisa.openapi.brands.BRANDS).
BRAND = "looker"

#: How many rows a paged list asks for at once.
PAGE = 500


class LookerRefused(RuntimeError):
    """Looker refused a call. ``path``: which; ``status``: its HTTP status; the message is
    Looker's own."""

    def __init__(self, path: str, status: int, message: str):
        super().__init__(f"Looker refused {path} ({status}): {message}")
        self.path = path
        self.status = status


Headers = Callable[[], Awaitable[dict[str, str]]]


def auth_headers(auth: Any) -> Headers:
    """The headers a call carries for ``auth`` (core.auth_models.ApiAuth), as the OpenAPI source's
    own calls apply it: the token grant is a blocking call, made off the event loop."""
    from provisa.api_source.caller import _apply_auth

    async def headers() -> dict[str, str]:
        applied: dict[str, str] = {}
        await asyncio.to_thread(_apply_auth, auth, applied, {})
        return applied

    return headers


class LookerApi:
    """API 4.0 of one Looker instance. ``base_url`` ends in /api/4.0."""

    def __init__(
        self, base_url: str, headers: Headers, client: httpx.AsyncClient, page: int = PAGE
    ):
        self.base_url = base_url.rstrip("/")
        self.page = page  # how many rows a paged list or System Activity query asks for
        self._headers = headers
        self._client = client

    @classmethod
    async def of_source(cls, conn: Connection, source: Any, client: httpx.AsyncClient) -> LookerApi:
        """The API of a registered Looker source: its brand's address from its setup, and the key
        pair stored for its calls."""
        from pydantic import TypeAdapter

        from provisa.api_source.openapi_endpoint import stored_openapi_auth
        from provisa.core.auth_models import ApiAuth
        from provisa.openapi.brands import BRANDS, brand_of

        brand = brand_of(source.path, source.federation_hints)
        if brand is None or brand.id != BRAND:
            raise ValueError(f"source {source.id} is not a Looker source")
        stored = await stored_openapi_auth(conn, source.id)
        if stored is None:
            raise ValueError(f"source {source.id} has no API key pair stored")
        auth = TypeAdapter(ApiAuth).validate_python(stored)
        return cls(BRANDS[BRAND].base_url(source.brand_setup), auth_headers(auth), client)

    async def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = await self._client.request(
            method, self.base_url + path, headers=await self._headers(), **kwargs
        )
        if resp.status_code >= 400:
            try:
                message = resp.json().get("message") or resp.text
            except ValueError:
                message = resp.text
            raise LookerRefused(path, resp.status_code, message)
        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.text

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return await self._send("GET", path, params=params)

    async def post(self, path: str, body: dict[str, Any]) -> Any:
        return await self._send("POST", path, json=body)

    async def paged(self, path: str) -> list[dict]:
        """Every row of a list Looker pages by ``limit`` and ``offset``."""
        rows: list[dict] = []
        while True:
            page = await self.get(path, {"limit": self.page, "offset": len(rows)})
            rows.extend(page)
            if len(page) < self.page:
                return rows
