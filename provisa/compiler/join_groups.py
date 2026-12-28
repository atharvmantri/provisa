# Copyright (c) 2026 Kenneth Stott
# Canary: 2d550a65-4a45-4734-a80c-d78047cb9473
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""Parenthesised join groups of a FROM -- ``(a JOIN b ON ..)`` -- written as the flat join they are.

The parser hangs a group's joins on its first item. The steps that read a SELECT's relations read
its FROM and joins, and ClickHouse has no such group: it reads one as ``(SELECT * FROM ..)``, whose
relations' own names nothing outside it can name."""

# Requirements: REQ-039, REQ-263

from __future__ import annotations

import sqlglot.expressions as exp

from provisa.compiler.cte_utils import relation_name, relations_given


def is_join_group(item: exp.Expr) -> bool:
    """Whether the FROM item ``item`` is parentheses about a join or about one relation, and not
    a derived table, however many parentheses that stands in."""
    if not isinstance(item, exp.Subquery):
        return False
    inner = item.this
    while isinstance(inner, exp.Subquery) and not (inner.args.get("alias") or _joins(inner)):
        inner = inner.this
    return not isinstance(inner, (exp.Select, exp.SetOperation, exp.Values))


def groups_flattened(tree: exp.Expr) -> None:  # REQ-039
    """Write, IN PLACE, each unaliased join group of ``tree`` as the flat join it is: the first
    item of a FROM or of another group, whose joins associate left to right; and one after a comma
    or on the right of an inner join, where that keeps its rows and what each name in it reads
    (:func:`_spliced`). Any other is left as it stands, and so is one of a FROM that ClickHouse
    reads another way when flat (:func:`_beside_outer_join`, :func:`_by_shared_names`)."""
    for group in reversed(list(tree.find_all(exp.Subquery))):  # the inner of nested ones first
        if not _bare_group(group):
            continue
        holder, first = group.parent, group.this
        if _beside_outer_join(group) or _by_shared_names(group):
            continue
        if isinstance(holder, exp.Join) and holder.this is group:
            _spliced(holder, group)
        elif isinstance(holder, exp.From) and isinstance(holder.parent, exp.Select):
            select = holder.parent
            joins = [*_joins(first), *_joins(group), *_joins(select)]
            first.set("joins", None)
            group.replace(first)
            select.set("joins", joins)
        elif isinstance(first, exp.Lateral):
            continue  # its joins stand on the parentheses about it (put_in_place)
        elif isinstance(holder, (exp.From, exp.Subquery)) and holder.this is group:
            first.set("joins", [*_joins(first), *_joins(group)])
            group.replace(first)


def put_in_place(item: exp.Expr, relation: exp.Expr) -> None:  # REQ-039
    """Replace the FROM item ``item`` by ``relation``, which reads the same rows another way, with
    the joins written on ``item`` moved onto it, or onto parentheses about it where it is a VALUES
    or a LATERAL, which SQLGlot writes no joins after."""
    joins = _joins(item)
    item.set("joins", None)
    if joins and isinstance(relation, (exp.Values, exp.Lateral)):
        relation = exp.Subquery(this=relation)
    item.replace(relation)
    if joins:
        relation.set("joins", joins)


def groups_left(tree: exp.Expr) -> list[exp.Subquery]:
    """Each join group that stands in a FROM or a join of ``tree`` and ClickHouse does not read as
    PostgreSQL does: one with no alias, and one of a FROM that holds an outer join, or a comma
    and a NATURAL JOIN."""
    return [
        group
        for group in tree.find_all(exp.Subquery)
        if isinstance(group.parent, (exp.From, exp.Join, exp.Subquery))
        and is_join_group(group)
        and (_bare_group(group) or _beside_outer_join(group) or _by_shared_names(group))
    ]


def _beside_outer_join(group: exp.Subquery) -> bool:
    """Whether the FROM ``group`` stands in holds an outer join, in the group or outside it.
    ClickHouse's gives 0 or '' where a row has no match, not NULL, and it reads a comma as a CROSS
    JOIN, which an outer join after it would then keep the rows of."""
    first, joins = _from_of(group)
    return _holds_outer_join(first) or _any_outer(joins)


def _by_shared_names(group: exp.Subquery) -> bool:
    """Whether the FROM ``group`` stands in holds a comma and a NATURAL JOIN, which ClickHouse joins
    by the names of what stands before the comma too."""
    _, joins = _from_of(group)
    return any(_comma(join) for join in joins) and any(join.method == "NATURAL" for join in joins)


def _from_of(group: exp.Subquery) -> tuple[exp.Expr, list[exp.Join]]:
    """The first item of the FROM ``group`` stands in, and the joins written after it. A DELETE's
    USING is a list of items, each its own: the one that holds ``group``, and the joins on it."""
    item: exp.Expr = group
    while True:
        holder = item.parent
        if isinstance(holder, (exp.Join, exp.From)):  # a Join of a SELECT, or one on an item
            holder = holder.parent
        if isinstance(holder, (exp.Select, exp.Update)):
            first = holder.args["from_"].this
            return first, [*_joins(first), *_joins(holder)]
        if not isinstance(holder, (exp.Table, exp.Subquery)):
            return item, _joins(item)
        item = holder


def _holds_outer_join(item: exp.Expr) -> bool:
    """Whether the FROM item ``item`` holds an outer join: among those written on it or, of a join
    group, in its parentheses. One in a derived table's query is that query's own."""
    inside = isinstance(item, exp.Subquery) and is_join_group(item)
    return _any_outer(_joins(item)) or (inside and _holds_outer_join(item.this))


def _any_outer(joins: list[exp.Join]) -> bool:
    return any(join.side or _holds_outer_join(join.this) for join in joins)


def _comma(join: exp.Join) -> bool:
    return not any(join.args.get(k) for k in ("on", "using", "kind", "side", "method"))


def _joins(item: exp.Expr) -> list[exp.Join]:
    return item.args.get("joins") or []


def _bare_group(item: exp.Subquery) -> bool:
    return is_join_group(item) and not {k for k, v in item.args.items() if v} - {"this", "joins"}


def _plain(join: exp.Join) -> bool:
    """Whether ``join`` is an inner or cross join, by an ON at most."""
    if {k for k, v in join.args.items() if v} - {"this", "on", "kind"}:
        return False
    return str(join.args.get("kind") or "").upper() in ("", "INNER", "CROSS")


def _spliced(outer: exp.Join, group: exp.Subquery) -> None:
    """``x JOIN (a JOIN b ON p) ON q`` as ``x JOIN a ON q JOIN b ON p`` where ``q`` reads nothing
    of ``b``, else as ``x CROSS JOIN a JOIN b ON p AND q``; and ``x, (a JOIN b ON p)`` as
    ``x, a JOIN b ON p``, for a comma binds looser than the joins after it and a CROSS JOIN does
    not. In place. Left as it stands where one of the joins is not a plain inner one, or where
    ``x`` could answer a name of the group's: a bare one, one both sides go by, or one a LATERAL
    or a function in the group reads."""
    first, inner = group.this, [*_joins(group.this), *_joins(group)]
    holder = outer.parent
    if not inner:  # parentheses about one relation
        group.replace(first)
        return
    if holder is None or outer not in _joins(holder):
        return
    at = next(i for i, join in enumerate(_joins(holder)) if join is outer)
    from_ = holder.args.get("from_") if isinstance(holder, exp.Select) else None
    before = [from_.this] if from_ is not None else [holder]
    around = {
        relation_name(item).lower()
        for given in [*before, *(j.this for i, j in enumerate(_joins(holder)) if i != at)]
        for item in relations_given(given)
    }
    given = [first, *(join.this for join in inner)]
    relations = [item for one in given for item in relations_given(one)]
    joined = {relation_name(item).lower() for join in inner for item in relations_given(join.this)}
    within = [column for join in inner for column in _read_by(join)]
    if (
        not all(_plain(join) for join in [outer, *inner])
        or any(not isinstance(item, (exp.Table, exp.Subquery)) for item in relations)
        or any(
            isinstance(i, exp.Table) and not isinstance(i.this, exp.Identifier) for i in relations
        )
        or not all(column.table for column in within)
        or around & {relation_name(item).lower() for item in relations}
    ):
        return
    on = outer.args.get("on")
    early = on is None or all(
        c.table and c.table.lower() not in joined for c in on.find_all(exp.Column)
    )
    first.set("joins", None)
    outer.set("this", first)
    if on is not None and not early:
        outer.set("on", None)
        outer.set("kind", "CROSS")
        last = inner[-1]
        own = last.args.get("on")
        last.set("kind", None)
        last.set("on", on if own is None else exp.and_(own, on, copy=False))
    joins = _joins(holder)
    holder.set("joins", [*joins[: at + 1], *inner, *joins[at + 1 :]])


def _read_by(join: exp.Join) -> list[exp.Column]:
    """The columns the conditions of ``join`` read, and of the joins written on its item."""
    on = join.args.get("on")
    own = [] if on is None else list(on.find_all(exp.Column))
    return own + [column for hung in _joins(join.this) for column in _read_by(hung)]
