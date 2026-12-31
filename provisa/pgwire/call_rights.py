# Copyright (c) 2026 Kenneth Stott
# Canary: 4e681e84-0e12-46b9-85a8-cdd29e6607cf
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a client's statement may call, judged where it enters the one pipeline (REQ-870, REQ-1156,
REQ-1928): the commands the role may use, read from the model in force, and the rule itself
(:mod:`provisa.compiler.called_functions`)."""

# Requirements: REQ-870, REQ-1156, REQ-1928, REQ-1386

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import sqlglot.expressions as exp


def commands_judged(state: Any, role_id: str, governance: Callable[[], Any] | None = None) -> Any:
    """The registered commands, and those ``role_id`` may use
    (``mutation_authz.command_reachable``), an agent only where its person is entitled to it."""
    from provisa.agents.as_command import withheld
    from provisa.compiler.called_functions import commands_of
    from provisa.security.mutation_authz import command_reachable

    registries = ("tracked_functions", "tracked_webhooks", "column_transforms")
    # A registry not loaded holds no command, and a name of none is refused.
    functions, webhooks, transforms = (getattr(state, r, None) or {} for r in registries)
    every = [*functions.values(), *webhooks.values()]

    def is_column(name: str) -> bool:
        return governance is not None and any(
            column.lower() == name
            for columns in governance().all_columns.values()
            for column, _ in columns
        )

    if not every:
        return commands_of((), (), transforms, is_column)
    role = state.roles[role_id]
    usable = [c for c in every if command_reachable(c, role) and not withheld(state, role_id, c)]
    return commands_of(every, usable, transforms, is_column)


def columns_served(gov_ctx: Any) -> dict[str, bool]:
    """The columns the role ``gov_ctx`` governs is served, by each name it reads them by, in lower
    case, and whether one of that name may hold fields: a JSON column, or one of no known type."""
    from provisa.compiler.stage2 import exposed_names
    from provisa.core.catalog_types import is_json_type

    served: dict[str, bool] = {}
    for table_id, columns in gov_ctx.all_columns.items():
        visible = gov_ctx.visible_columns.get(table_id)
        exposed = exposed_names(gov_ctx, table_id)
        for name, dtype in columns:
            if visible is not None and name not in visible:
                continue
            for read_as in {name.lower(), exposed.get(name, name).lower()}:
                served[read_as] = served.get(read_as, False) or not dtype or is_json_type(dtype)
    return served


async def refuse_calls(
    tree: exp.Expr,
    text: str,
    role_id: str,
    state: Any,
    governance: Callable[[], Any] | None = None,
) -> None:
    """Refuse the statement ``tree``, read from ``text``, where it calls a function ``role_id`` may
    not: V009 for each, recorded as a denial. ``tree`` is as its caller wrote it. ``governance``
    gives the role's governance; None for a statement of the system catalog, which reads the
    fields of no registered table."""
    if tree.find(exp.Func, exp.Dot, exp.Operator) is None:
        return
    from provisa.compiler.called_functions import reads_fields, refused_calls, refused_fields

    commands = commands_judged(state, role_id, governance)
    refused = refused_calls(tree, commands, lambda: state.federation_engine.dialect)
    if reads_fields(tree):
        served = {} if governance is None else columns_served(governance())
        refused += refused_fields(tree, served)
    await _refuse(refused, text, role_id, state)


async def refuse_named_calls(tree: exp.Expr, text: str, role_id: str, state: Any) -> None:
    """Refuse a statement another language was translated to, ``tree``, where it holds a function
    its caller named that no command was put in place of (``refused_names``), as
    :func:`refuse_calls` does a SQL statement's."""
    from provisa.compiler.called_functions import refused_names

    await _refuse(refused_names(tree), text, role_id, state)


async def _refuse(refused: list[Any], text: str, role_id: str, state: Any) -> None:
    if not refused:
        return
    from provisa.audit.pipeline import write_denial
    from provisa.compiler.sql_validator import GovernanceRefused

    await write_denial(text, role_id, None, None, state)
    raise GovernanceRefused(refused)
