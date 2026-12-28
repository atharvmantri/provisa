# Copyright (c) 2026 Kenneth Stott
# Canary: 8c1f0e52-6d3b-4a97-b1c4-5e90a7d2f836
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""The names a stored view's computed columns are stored under (REQ-2131).

An engine names a computed select item that says no alias in its own way: by the column it holds, by
the function as the engine calls it, or by the item's text. The build of a view read from its stored
rows, and the reader's rules on those rows, both take the definition with every such item named here
(:func:`named_items`), so the name a column is stored under is the one the rules know it by."""

# Requirements: REQ-039, REQ-2131

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from sqlglot import exp

from provisa.mv.item_columns import gives_one_column

if TYPE_CHECKING:
    from provisa.mv.models import MVDefinition


def expands_items(mv: "MVDefinition", state: Any) -> bool:
    """Whether a build of ``mv`` may run on an engine that makes several columns of one item: on
    any but PostgreSQL, the engine and each source it reads (one read whole at its source is built
    there, REQ-2108). So too where what it reads is not known yet."""
    engine = state.federation_engine
    if engine is None or engine.dialect != "postgres" or not mv.read_sources:
        return True
    return any(state.source_dialects.get(source) != "postgres" for source in mv.read_sources)


#: The meta key of an alias :func:`named_items` gave.
_GIVEN = "provisa_name_given"

#: What Provisa's own forms name a column on an engine, where PostgreSQL's name is another: a
#: range's constructor is written as a CASE there, a money's arithmetic as a numeric's.
_OF_A_FORM = frozenset(
    {"case", "make_interval_fields", "money_bytes", "money_input", "money_words", "numeric"}
)
_PLAIN = re.compile(r"[^\W\d][\w$]*")


def named_items(
    tree: exp.Expr,  # pyright: ignore[reportPrivateImportUsage]
    transforms: Collection[str],
    expands: bool = True,
) -> exp.Expr:  # pyright: ignore[reportPrivateImportUsage]
    """The definition ``tree``, each computed item of every SELECT in it that says no alias given
    one in place: PostgreSQL's name of it, and, for a later item of that name, the name with a
    number. A name the definition itself gives is never avoided, so both sides see the two columns
    that share it.

    Left as they are: a column, a star, an item that may be several columns
    (``item_columns.gives_one_column``), a call of one of the column ``transforms``, which names
    its own, and the whole of a definition built on PostgreSQL alone (not ``expands``), which gives
    each item its name itself and stores no two columns of one."""
    if not expands:
        return tree
    called = {name.lower() for name in transforms}
    for select in list(tree.find_all(exp.Select)):
        said: Counter[str] = Counter()
        for item in list(select.expressions):
            if _named(item) or not gives_one_column(item):
                continue
            if isinstance(item, exp.Anonymous) and item.name.lower() in called:
                continue
            name = _name_of(item)
            before = said[name.casefold()]
            said[name.casefold()] += 1
            alias = exp.Alias(
                alias=exp.to_identifier(f"{name}_{before}" if before else name, quoted=True)
            )
            alias.meta[_GIVEN] = True
            item.replace(alias)
            alias.set("this", item)
    return tree


def name_given(item: exp.Expr) -> bool:  # pyright: ignore[reportPrivateImportUsage]
    """Whether the alias of ``item`` is one :func:`named_items` gave it."""
    return bool(item.meta.get(_GIVEN))


def name_passed_up(item: exp.Expr) -> bool:  # pyright: ignore[reportPrivateImportUsage]
    """Whether the name :func:`named_items` gave ``item`` is that of the column whose value the
    item is, so that it names no other value."""
    held = item
    while True:
        if isinstance(held, exp.Subquery) and isinstance(held.this, exp.Select):
            held = held.this.expressions[0]
        elif isinstance(held, (exp.Paren, exp.Cast, exp.Collate, exp.Subquery)) or name_given(held):
            held = held.this
        else:
            break
    return (
        name_given(item)
        and isinstance(held, exp.Column)
        and held.name.casefold() == item.alias.casefold()
    )


def may_be_an_engine_s(name: str) -> bool:
    """Whether an engine may call a computed item it is told no name of ``name``, though
    PostgreSQL's name of the item is another: by its text, which is no plain word, or as a form of
    it is called."""
    return _PLAIN.fullmatch(name) is None or name.lower() in _OF_A_FORM


def _named(item: exp.Expr) -> bool:  # pyright: ignore[reportPrivateImportUsage]
    """Whether ``item`` says its name: a column, a star, or an item with an alias, which a query in
    parentheses holds itself."""
    if isinstance(item, exp.Subquery):
        return bool(item.args.get("alias"))
    return isinstance(item, (exp.Alias, exp.Aliases, exp.Column, exp.Star))


def _name_of(item: exp.Expr) -> str:  # pyright: ignore[reportPrivateImportUsage]
    """PostgreSQL's name of the computed ``item``, an unquoted name in it folded."""
    from provisa.transpiler.function_macros import column_name  # noqa: PLC0415

    folded = item.copy()
    for identifier in folded.find_all(exp.Identifier):
        if not identifier.quoted:
            identifier.set("this", identifier.name.lower())
    return column_name(folded)
