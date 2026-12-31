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

from typing import Any

import sqlglot.expressions as exp


def commands_judged(state: Any, role_id: str) -> Any:
    """The registered commands, and those ``role_id`` may use
    (``mutation_authz.command_reachable``), an agent only where its person is entitled to it."""
    from provisa.agents.as_command import withheld
    from provisa.compiler.called_functions import commands_of
    from provisa.security.mutation_authz import command_reachable

    every = [*state.tracked_functions.values(), *state.tracked_webhooks.values()]
    role = state.roles[role_id]
    usable = [c for c in every if command_reachable(c, role) and not withheld(state, role_id, c)]
    return commands_of(every, usable)


async def refuse_calls(tree: exp.Expr, text: str, role_id: str, state: Any) -> None:
    """Refuse the statement ``tree``, read from ``text``, where it calls a function ``role_id`` may
    not: V009 for each, recorded as a denial. ``tree`` is as its caller wrote it."""
    if tree.find(exp.Func) is None:
        return
    from provisa.compiler.called_functions import refused_calls

    await _refuse(
        refused_calls(tree, commands_judged(state, role_id), state.federation_engine.dialect),
        text,
        role_id,
        state,
    )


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
