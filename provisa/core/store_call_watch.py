# Copyright (c) 2026 Kenneth Stott
# Canary: 07f79f34-32da-411b-9be2-ad40e02b882b
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a PostgreSQL engine tells the store call of the thread that uses it (REQ-2410): which
connection the thread uses, from the pool's check of it, before it is handed out, until it is
given back; and how long a connection attempt may take.

The engine is told when it is built, before anything else holds it. SQLAlchemy's listeners are not
to be added while another thread runs them: a listener added while another thread opens a
connection changes what that thread is running (``deque mutated during iteration``). The call
itself is :mod:`provisa.audit.store_call`'s."""

# Requirements: REQ-2410

from __future__ import annotations

import math
import threading
import time
import weakref
from typing import Any, Protocol

from sqlalchemy import event
from sqlalchemy.engine import Engine

#: The least a connection attempt is given; the driver counts in whole seconds.
_CONNECT_S = 2


class StoreCall(Protocol):
    """The store call a thread is in."""

    #: When it ends, on the monotonic clock.
    ends: float

    def uses(self, conn: Any) -> None: ...

    def returns(self, conn: Any) -> None: ...


class _Here(threading.local):
    call: StoreCall | None = None


#: The store call of this thread, set by :func:`provisa.audit.store_call.store_call`.
here = _Here()

_watched: "weakref.WeakSet[Engine]" = weakref.WeakSet()


def _uses(conn: Any, *_event: Any) -> None:
    if here.call is not None:
        here.call.uses(conn)


def _returns(conn: Any, _record: Any) -> None:
    if here.call is not None and conn is not None:
        here.call.returns(conn)


def _connects(_dialect: Any, _record: Any, _args: Any, params: dict[str, Any]) -> None:
    """A connection attempt ends with the call it is for. ``params`` are this attempt's own."""
    call = here.call
    if call is not None:
        left = max(_CONNECT_S, math.ceil(call.ends - time.monotonic()))
        params["connect_timeout"] = min(int(params.get("connect_timeout") or left), left)


def watch(engine: Engine) -> None:
    """Have ``engine``, just built and held by no one else, tell the store call of the thread that
    uses it which connection it uses. Only a PostgreSQL engine: no other has a server that can stop
    answering."""
    if engine.dialect.name != "postgresql":
        return
    dialect: Any = engine.dialect  # its do_ping is replaced on this one instance
    ping = dialect.do_ping

    def do_ping(conn: Any) -> bool:
        _uses(conn)
        return ping(conn)

    # SQLAlchemy has no event before its pre-ping, the first thing to wait on a stuck server.
    dialect.do_ping = do_ping
    event.listen(engine, "do_connect", _connects)
    # First of its listeners: the dialect's own ask the server things.
    event.listen(engine, "connect", _uses, insert=True)
    event.listen(engine, "checkout", _uses)
    event.listen(engine, "checkin", _returns)
    _watched.add(engine)


def watched(engine: Engine) -> bool:
    """Whether ``engine`` tells a store call the connections it uses (:func:`watch`)."""
    return engine in _watched
