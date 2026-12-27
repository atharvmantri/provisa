# Copyright (c) 2026 Kenneth Stott
# Canary: 9a092d04-7260-4471-95cf-b4886b2bef54
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""The MongoDB source type (REQ-2251). A pipeline table (one with a query template) is read
once per statement (REQ-1980)."""

# Requirements: REQ-2251, REQ-2489
from __future__ import annotations

from typing import Any

from provisa.core.source_type_descriptor import SourceDescriptor


def _read_once(table: dict, state: Any) -> bool:
    return bool(table.get("query_template"))


def _serves_as_table(state: Any, source_id: str, table_name: str) -> bool:
    """REQ-2489: a collection table is served by the built-in code source as a table where an
    engine attaches it; a pipeline table stays Provisa's native read (REQ-1980)."""
    from provisa.mongodb.code_source import serves_as_table

    return serves_as_table(state, source_id, table_name)


DESCRIPTORS: tuple[SourceDescriptor, ...] = (
    SourceDescriptor(
        "mongodb",
        None,
        change_feed=True,
        document_paths_on_engine=True,
        read_once_per_statement=_read_once,
        engine_only=True,
        adapter="provisa.mongodb.source",
        materialize_only=True,
        path_columns="resolved",
        row_fetch_by_keys="provisa.events.source_loader:make_mongodb_keyed_loader",
        live_strategies=frozenset({"native", "poll"}),
        serves_as_table=_serves_as_table,
    ),
)
