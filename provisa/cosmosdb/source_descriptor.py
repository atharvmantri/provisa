# Copyright (c) 2026 Kenneth Stott
# Canary: 37a97cbd-2bed-48f3-9088-6c00040748cf
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""The Azure Cosmos DB source type (REQ-2251). A table with a query or parameters is read once
per statement (REQ-1982); a container table is read live through its built-in Rust code source
where an engine attaches it (REQ-2491, cosmosdb.code_source)."""

# Requirements: REQ-2251, REQ-2491
from __future__ import annotations

from typing import Any

from provisa.core.source_type_descriptor import SourceDescriptor


def _read_once(table: dict, state: Any) -> bool:
    from provisa.cosmosdb.table import has_parameters

    return bool(table.get("query_template")) or has_parameters(table)


def _serves_as_table(state: Any, source_id: str, table_name: str) -> bool:
    """REQ-2491: a container table is served by the built-in code source as a table where an
    engine attaches it; a query table, or one taking a parameter, stays the Python reader's."""
    from provisa.cosmosdb.code_source import serves_as_table

    return serves_as_table(state, source_id, table_name)


DESCRIPTORS: tuple[SourceDescriptor, ...] = (
    SourceDescriptor(
        "cosmosdb",
        None,
        read_once_per_statement=_read_once,
        engine_only=True,
        adapter_fetch=True,
        materialize_only=True,
        path_columns="resolved",
        row_fetch_by_keys="provisa.cosmosdb.loader:make_cosmosdb_keyed_loader",
        serves_as_table=_serves_as_table,
    ),
)
