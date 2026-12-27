# Copyright (c) 2026 Kenneth Stott
# Canary: 8b2e6d41-7c3a-4f19-b0d5-2a9e4c6f1e83
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Fix the plan (REQ-2479): the steps of a run that answered become the agent's plan.

The run is the conversation of a message the agent answered by reasoning, ending in a call of
``update_results`` that succeeded. Each result it named is taken from a step: a query becomes a
query step, a command a command step, and a text is kept as written, its figures named, so that it
is filled in on each run. Each value of the ask the run was given is turned into a parameter where
the run used it: a literal of a statement (found in its syntax tree, never in its text), an
argument of a command, or a word of a text. A step that cannot be written this way is named and the
plan is not fixed. The plan is shown to the author, who reads, edits and saves it as any change of
the agent; nothing here keeps it.
"""

# Requirements: REQ-2479

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from provisa.agents.chat_page import (
    UPDATE_RESULTS,
    _asked_by_a_person,
    _field,
    _Step,
    _steps,
)
from provisa.agents.contract import contract_of
from provisa.agents.plan import CommandStep, FromAsk, Given, PlanStep, QueryStep, TextStep

#: The dialect the chat's statements are written in (``api.mcp.sql_quoting``).
_DIALECT = "postgres"


class PlanNotFixed(ValueError):
    """Why the run cannot be the agent's plan, naming the step."""


def _same(literal: exp.Literal, value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if literal.is_string:
        return isinstance(value, str) and literal.this == value
    return isinstance(value, int | float) and float(literal.this) == float(value)


def _matching(name: str, value: Any, asked: Mapping[str, Any], what: str) -> FromAsk | None:
    """The value of the ask ``value`` is, or None; PlanNotFixed when it is more than one."""
    named = [k for k, v in asked.items() if _equal(v, value)]
    if len(named) > 1:
        raise PlanNotFixed(
            f"the step {name!r}: {what} {json.dumps(value, default=str)} is the value of "
            f"{' and '.join(named)}; give them different values and fix the plan again"
        )
    return FromAsk(ask=named[0]) if named else None


def _equal(given: Any, value: Any) -> bool:
    if isinstance(given, bool) or isinstance(value, bool):
        return given is value
    return given == value


def _query(name: str, sql: str, asked: Mapping[str, Any], gives: str | None) -> QueryStep:
    """The run's statement as a query step, each literal that is a value of the ask a ``$N``."""
    try:
        tree = sqlglot.parse_one(sql, read=_DIALECT)
    except ParseError as exc:
        raise PlanNotFixed(f"the step {name!r}: its statement does not parse: {exc}") from exc
    if tree.find(exp.Parameter, exp.Placeholder) is not None:
        raise PlanNotFixed(f"the step {name!r}: its statement already has parameters")
    params: list[Given] = []
    for literal in list(tree.find_all(exp.Literal)):
        named = [k for k, v in asked.items() if _same(literal, v)]
        if len(named) > 1:
            raise PlanNotFixed(
                f"the step {name!r}: the literal {literal.sql(dialect=_DIALECT)} is the value of "
                f"{' and '.join(named)}; give them different values and fix the plan again"
            )
        if named:
            params.append(FromAsk(ask=named[0]))
            literal.replace(exp.Parameter(this=exp.Literal.number(len(params))))
    return QueryStep(
        name=name, does="query", sql=tree.sql(dialect=_DIALECT), params=params, gives=gives
    )


def _command(name: str, step: _Step, asked: Mapping[str, Any], gives: str | None) -> CommandStep:
    arguments: dict[str, Given] = {}
    for key, value in step.arguments["arguments"].items():
        parameter = _matching(name, value, asked, f"the argument {key!r}")
        arguments[key] = value if parameter is None else parameter
    return CommandStep(
        name=name,
        does="command",
        command=step.arguments["name"],
        arguments=arguments,
        gives=gives,
    )


def _text(name: str, text: str, asked: Mapping[str, Any]) -> TextStep:
    """The text as written, each word that is a value of the ask standing for it."""
    for key, value in asked.items():
        if isinstance(value, str | int | float) and not isinstance(value, bool) and str(value):
            text = re.sub(rf"(?<!\w){re.escape(str(value))}(?!\w)", f"${{{key}}}", text)
    return TextStep(name=name, does="text", text=text, gives=name)


def _from_step(
    name: str, number: int, steps: Mapping[int, _Step], asked: Mapping[str, Any], gives: str | None
) -> PlanStep:
    step = steps.get(number)
    if step is None:
        raise PlanNotFixed(f"the result {name!r} names step {number}, which the run does not have")
    if step.name == "run_sql":
        return _query(name, step.arguments["sql"], asked, gives)
    if step.name == "call_command":
        return _command(name, step, asked, gives)
    raise PlanNotFixed(
        f"the result {name!r} came from step {number}, a call of {step.name}, which a plan cannot "
        "make: replace it with a query or a command"
    )


def _last_update(convo: list[Any]) -> Mapping[str, Any]:
    """The arguments of the run's last call of update_results that succeeded."""
    calls: dict[str, Mapping[str, Any]] = {}
    last = None
    for message in convo:
        if isinstance(message["content"], str):
            continue
        for block in message["content"]:
            kind = _field(block, "type")
            if kind == "tool_use" and _field(block, "name") == UPDATE_RESULTS:
                calls[_field(block, "id")] = _field(block, "input")
            elif kind == "tool_result" and _field(block, "tool_use_id") in calls:
                if not _field(block, "is_error"):
                    last = calls[_field(block, "tool_use_id")]
    if last is None:
        raise PlanNotFixed("the run gave no results; a plan is fixed from a run that answered")
    return last


def fixed(
    agent: Mapping[str, Any], convo: list[Any], asked: Mapping[str, Any], nudge: str
) -> list[PlanStep]:
    """The plan the run ``convo`` of ``agent`` makes, for the values ``asked`` it was given; ``nudge``
    is the chat's own message, which no person wrote. PlanNotFixed names what keeps it from
    being one."""
    contract = contract_of(agent)
    if not contract.results:
        raise PlanNotFixed("the agent declares no results, so a run of it has no steps to keep")
    update = _last_update(convo)
    named = update["results"]
    steps = _steps(convo, _asked_by_a_person(nudge))
    taken: list[tuple[int, PlanStep]] = []
    texts: list[PlanStep] = []
    for result in contract.returned():
        if result.type == "text":
            texts.append(_text(result.name, named[result.name], asked))
        elif result.type == "image":
            command = None if result.source is None else result.source.command
            if command is None:
                continue  # a chart: Provisa draws it from its result, and no step makes it
            calls = [
                n for n, s in steps.items() if s.current and s.arguments.get("name") == command
            ]
            if not calls:
                raise PlanNotFixed(f"the image {result.name!r}: the run did not call {command!r}")
            taken.append((calls[-1], _from_step(result.name, calls[-1], steps, asked, None)))
        else:
            number = named[result.name]
            taken.append((number, _from_step(result.name, number, steps, asked, result.name)))
    return [step for _, step in sorted(taken, key=lambda t: t[0])] + texts
