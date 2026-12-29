# Copyright (c) 2026 Kenneth Stott
# Canary: 3d1f6b0a-58c7-4e92-a4d6-91c7e2f08b35
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A write carried out in two steps that fails leaves nothing written, as the same write in one
statement leaves nothing (REQ-039): its writes by key, and the statement's query over the rows
they return, are one transaction on the target's source."""

# Requirements: REQ-039, REQ-1366

from __future__ import annotations

import pytest

from tests.unit.asked_as import _a_person_asks  # noqa: F401
from tests.unit.test_approval_hook_holds import two  # noqa: F401
from tests.unit.test_governed_plan_stages import _no_rebuild, pipeline  # noqa: F401
from tests.unit.test_write_reads_governed import _ITEMS, pg, shop, shop_by_keys  # noqa: F401

_KEYED = "WHERE i.id IN (SELECT t.code_id FROM shop.tag AS t)"
_UPDATE = f"UPDATE shop.item AS i SET note = 'x' {_KEYED}"
_FAILING = {
    "update": f"{_UPDATE} RETURNING id, CAST(note AS integer) AS n",
    "delete": f"DELETE FROM shop.item AS i {_KEYED} RETURNING id, CAST(note AS integer) AS n",
    "a query over an update": (
        f"WITH w AS ({_UPDATE} RETURNING id, note) SELECT sum(CAST(note AS integer)) FROM w"
    ),
    "a query over an insert": (
        "WITH w AS (INSERT INTO shop.item (id, note) VALUES (9, 'n') RETURNING id, note) "
        "SELECT CAST(note AS integer) AS n FROM w"
    ),
}


@pytest.fixture(params=["one step", "two steps"])
def either(request):
    return request.getfixturevalue("shop" if request.param == "one step" else "shop_by_keys")


@pytest.mark.parametrize("sql", list(_FAILING.values()), ids=list(_FAILING))
async def test_a_returning_that_fails_leaves_nothing_written(either, sql):
    with pytest.raises(Exception, match="(?i)invalid input syntax|could not convert"):
        await either.run(sql)
    assert either.items() == _ITEMS
