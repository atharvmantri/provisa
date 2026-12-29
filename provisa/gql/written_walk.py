# Copyright (c) 2026 Kenneth Stott
# Canary: 4986ef18-718d-447b-bfe2-1b639eac4ce8
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A walk over nodes of several types, written out hop by hop (REQ-603, REQ-348).

A walk whose statement gives its greatest number of hops needs no recursion: the walks of ``n`` hops
that stand at a node of one type are one relation, each read from those of ``n - 1`` hops by one
relationship. Every hop is then the relationship's own join, from the row of the node the walk
stands at, so the relationship guard checks each where it is made. That row is read again by its
table's registered primary key; of a table with none, whose row read again nothing knows as the
same, the relation carries the columns a hop, a path or the statement reads of it. One
recursion over nodes of several types names the node it stands at by its type and its key text
together, which is no relationship's condition, and the guard refuses it.

The relations' columns: ``__s<i>`` the start's key, ``__k<i>`` the key of the node reached, each in
the type its table holds it in; ``__trail`` the relationships taken; for a walk the statement names,
``__nodes`` and ``__rels``, what it took. The relation the statement reads adds ``__hops``."""

# Requirements: REQ-348, REQ-603

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import sqlglot.expressions as exp

from provisa.gql.translator_union import key_names

if TYPE_CHECKING:
    from provisa.gql.label_map import CypherLabelMap, NodeMapping, RelationshipMapping
    from provisa.gql.path_functions import Trail, _WalkHops

#: The most ways through the model a walk is written out for, each a sequence of relationships its
#: hops may take: a relation is read by every one that goes on from it, so what the relationship
#: guard traces, and an engine that reads a WITH in place plans, is each way. Past it the walk
#: recurses, one relation whatever its hops, as a walk with no greatest number of hops does.
MOST_WAYS = 500

HOPS, NODES, RELS = "__hops", "__nodes", "__rels"
_TRAIL = "__trail"
#: The column a walk's relation holds the nodes it took in: this module's, and a recursion's.
WALKED_NODES = (NODES, "nodes")


def _col(name: str, table: str) -> exp.Column:
    return exp.Column(this=exp.Identifier(this=name, quoted=True), table=exp.Identifier(this=table))


def _as(value: Any, name: str) -> Any:
    return exp.alias_(value, name, quoted=True)


def _read(nm: "NodeMapping", alias: str) -> Any:
    from provisa.gql.path_functions import _node_table

    return _node_table(nm, alias)


def _of(relation: str, alias: str) -> Any:
    return exp.alias_(exp.Table(this=exp.Identifier(this=relation)), alias=alias, table=True)


def same_key(nm: "NodeMapping", alias: str, side: str, walk: str) -> list[exp.Expression]:  # pyright: ignore[reportPrivateImportUsage]  # lib omits __all__
    """That ``alias``, a row of ``nm``'s table, is the node the walk's ``side`` (``s`` its start,
    ``k`` the node reached) names."""
    return [
        exp.EQ(this=_col(f"__{side}{i}", walk), expression=_col(name, alias))
        for i, name in enumerate(key_names(nm))
    ]


def reads_itself(name: str, walk: Any) -> bool:
    """Whether ``walk``, a walk's relation of that name, is a recursion."""
    return any(table.name == name for table in walk.find_all(exp.Table) if not table.db)


@dataclass(frozen=True)
class WrittenWalk:
    """The relations a walk is written out as."""

    #: Each relation, by its name, in the order one reads another.
    relations: tuple[tuple[str, Any], ...]
    #: The relation of the walks ending at a node of each type.
    ends: dict[str, Any]
    start: "NodeMapping"
    #: Whether it carries the nodes and relationships it took.
    traced: bool

    @property
    def carried(self) -> list[str]:
        """The columns of an end's relation, but for the key of the node reached."""
        keys = [f"__s{i}" for i in range(len(key_names(self.start)))]
        return [*keys, HOPS, *((NODES, RELS) if self.traced else ())]

    def beside(self, arm: exp.Select, nm: "NodeMapping") -> exp.Select:
        """``arm``, a read of ``nm``'s table, as one row for each walk ending at each node, with
        the columns the walk carries. The row of a table with no registered primary key is the one
        the walk reached, which its relation carries."""
        alias = arm.args["from_"].this.alias
        reached = exp.Subquery(this=self.ends[nm.type_name].copy())
        if not known_by_its_key(nm):
            arm = arm.from_(exp.alias_(reached, alias, table=True))
            return arm.select(*(_col(name, alias) for name in self.carried))
        for column in arm.find_all(exp.Column):
            if not column.table:
                column.set("table", exp.to_identifier(alias))
        return arm.select(*(_col(name, "__walk") for name in self.carried)).join(
            exp.alias_(reached, "__walk", table=True),
            on=exp.and_(*same_key(nm, alias, "k", "__walk")),
            join_type="INNER",
        )

    def none(self, select: exp.Select) -> exp.Select:
        """``select``, of no row and no table, with the columns the walk carries, typed as they
        are where there is one."""
        from provisa.gql.path_walk import _json_list

        keys = [_as(_col(name, "_seed"), f"__s{i}") for i, name in enumerate(key_names(self.start))]
        taken = [_as(_json_list([]), name) for name in ((NODES, RELS) if self.traced else ())]
        return select.select(*keys, _as(exp.Literal.number(0), HOPS), *taken).from_(
            _read(self.start, "_seed")
        )


def _standing(
    rels: "list[RelationshipMapping]", start: str, ends: "set[str]", least: int, most: int
) -> list[set[str]]:
    """The types a walk can stand at after each number of hops from none to ``most``, where it goes
    on to an end or is at one."""
    reached = [{start}]
    for _ in range(most):
        reached.append({r.target_label for r in rels if r.source_label in reached[-1]})
    for hops in range(most, -1, -1):
        onward = reached[hops + 1] if hops < most else set()
        reached[hops] = {
            at
            for at in reached[hops]
            if (hops >= least and at in ends)
            or any(r.source_label == at and r.target_label in onward for r in rels)
        }
    return reached


def known_by_its_key(nm: "NodeMapping") -> bool:
    """Whether the key ``nm``'s rows are told apart by is its table's registered primary key: two
    reads of the table equal on it are one row to the relationship guard (REQ-603, V002)."""
    return {nm.read_as(column) for column in nm.pk_columns} == set(key_names(nm))


def furthest(rels: "list[RelationshipMapping]", start: str) -> int | None:
    """The most hops a walk from a node of type ``start`` can take over ``rels``; None where a type
    leads back to itself, and the rows alone say."""
    reached, hops = {start}, 0
    while reached := {r.target_label for r in rels if r.source_label in reached}:
        hops += 1
        if hops > len({r.target_label for r in rels}):
            return None
    return hops


def _ways(rels: "list[RelationshipMapping]", standing: list[set[str]]) -> int:
    """How many sequences of relationships, of any number of hops, stand where ``standing`` says a
    walk can; none where it reaches no end."""
    ways = dict.fromkeys(standing[0], 1)
    whole = sum(ways.values())
    for held in standing[1:]:
        ways = {
            at: sum(ways.get(r.source_label, 0) for r in rels if r.target_label == at)
            for at in held
        }
        whole += sum(ways.values())
    return whole


def written_walk(
    lm: "CypherLabelMap",
    name: str,
    start: "NodeMapping",
    ends: "set[str]",
    hops: "_WalkHops",
    least: int,
    most: int,
    trail: "Trail | None",
    seed_filter: "exp.Expression | None",  # pyright: ignore[reportPrivateImportUsage]  # lib omits __all__
    one_shape: bool,
    *,
    free: bool,
) -> WrittenWalk | None:
    """The walk from ``start`` over ``hops`` to a node of the types ``ends``, of ``least`` to
    ``most`` relationships, as relations named after ``name``; None for one that recurses: of nodes
    of one type to an end its pattern labels (``free``: it does not), or of a label whose nodes a
    graph session holds in parts, or of more ways than are written out, or from a table with no
    registered primary key: the statement joins the walk to its start's row, which the relationship
    guard has nothing to know as the same. One that reaches no end has
    no relation and no ``ends``."""
    from provisa.gql.path_functions import (
        _apply_hop,
        _bar,
        _edge_key,
        _hop_objects,
        _trail_of,
        _trail_with,
        _untaken,
    )
    from provisa.gql.path_walk import _json_list, concat
    from provisa.gql.select_builder import node_json, node_key_text

    # A start matched by a session's label is of one type here, whose own table the hops read; the
    # statement ties the walk to the rows it holds, by the same key under their own names.
    start = lm.nodes[start.type_name]
    rels = [r for r in hops.rels if r.source_label in lm.nodes and r.target_label in lm.nodes]
    met = {start.type_name} | {t for r in rels for t in (r.source_label, r.target_label)}
    if (len(met) == 1 and not free) or any(
        lm.nodes[t].table_name in lm.parts or t in lm.read_as for t in met
    ):
        return None
    if most > MOST_WAYS:
        return None
    standing = _standing(rels, start.type_name, ends, least, most)
    if _ways(rels, standing) > MOST_WAYS:
        return None
    if not known_by_its_key(start):
        return None

    numbered = {at: n for n, at in enumerate(sorted(met))}

    def named(hop: int, at: str) -> str:
        return f"{name}_{hop}_{numbered[at]}"

    def keyed(nm: "NodeMapping", alias: str, side: str) -> list[Any]:
        return [_as(_col(n, alias), f"__{side}{i}") for i, n in enumerate(key_names(nm))]

    def kept(select: exp.Select) -> exp.Select:
        return select if seed_filter is None else select.where(seed_filter.copy())

    def objects(rel: "RelationshipMapping", cur: str) -> tuple[Any, Any]:
        here, there = lm.nodes[rel.source_label], lm.nodes[rel.target_label]
        against = id(rel) in hops.against_stored
        return _hop_objects(rel, hops.type_of(rel), cur, here, there, against, one_shape)

    def reads(at: str) -> list[str]:
        """The columns a relation carries of its nodes of type ``at``: none where their row is read
        again by its key."""
        nm = lm.nodes[at]
        if known_by_its_key(nm):
            return []
        names = {*key_names(nm), *(nm.properties.values() if at in ends else ())}
        for rel in (r for r in rels if r.source_label == at):
            there = lm.nodes[rel.target_label]
            hop = _apply_hop(exp.select(), rel, "_cur", there, "_nxt", _read(there, "_nxt"))
            made = [hop] if trail is None else [hop, *objects(rel, "_cur")]
            names.update(
                c.name for part in made for c in part.find_all(exp.Column) if c.table == "_cur"
            )
        return sorted(names)

    carried = {at: reads(at) for at in met}

    def taking(rel: "RelationshipMapping", hop: int) -> exp.Select:
        here, there = lm.nodes[rel.source_label], lm.nodes[rel.target_label]
        cur = "_seed" if hop == 1 else "_cur"
        # The walk so far: the row it stands at itself, where that is not read again.
        walk = cur if carried[here.type_name] else "t"
        edge = _edge_key(
            hops.type_of(rel),
            node_key_text(cur, here),
            node_key_text("_nxt", there),
            id(rel) in hops.backward,
        )
        if hop == 1:
            select = exp.select(*keyed(start, cur, "s"), *keyed(there, "_nxt", "k"))
            select = select.select(_as(_bar(edge), _TRAIL)).from_(_read(here, cur))
        else:
            before = [_col(f"__s{i}", walk) for i in range(len(key_names(start)))]
            select = exp.select(*before, *keyed(there, "_nxt", "k"))
            taken = concat(_col(_TRAIL, walk), edge.copy(), exp.Literal.string("|"))
            select = select.select(_as(taken, _TRAIL)).from_(
                _of(named(hop - 1, here.type_name), walk)
            )
            if walk != cur:
                on = exp.and_(*same_key(here, cur, "k", walk))
                select = select.join(_read(here, cur), on=on, join_type="INNER")
        select = select.select(*(_col(n, "_nxt") for n in carried[there.type_name]))
        select = _apply_hop(select, rel, cur, there, "_nxt", _read(there, "_nxt"))
        # A walk takes no relationship twice (REQ-348).
        select = kept(select) if hop == 1 else select.where(_untaken(_col(_TRAIL, walk), edge))
        if trail is None:
            return select
        node, edge_object = objects(rel, cur)
        if hop == 1:
            nodes = _trail_of([node_json(cur, here), node], trail)
            taken_rels = _json_list([edge_object])
        else:
            nodes = _trail_with(_col(NODES, walk), node, trail)
            taken_rels = _trail_with(_col(RELS, walk), edge_object, trail)
        return select.select(_as(nodes, NODES), _as(taken_rels, RELS))

    def at_start() -> exp.Select:
        """The walks of no hop: each start where it is."""
        select = exp.select(*keyed(start, "_seed", "s"), *keyed(start, "_seed", "k"))
        select = kept(select.from_(_read(start, "_seed")))
        if trail is None:
            return select
        stays = _json_list([node_json("_seed", start)])
        return select.select(_as(stays, NODES), _as(_json_list([]), RELS))

    def together(selects: list[Any]) -> Any:
        whole = selects[0]
        for select in selects[1:]:
            whole = exp.Union(this=whole, expression=select, distinct=False)
        return whole

    relations: list[tuple[str, Any]] = []
    if least == 0 and start.type_name in ends:
        relations.append((named(0, start.type_name), at_start()))
    for hop in range(1, most + 1):
        for at in sorted(standing[hop]):
            ways = [
                taking(r, hop)
                for r in rels
                if r.target_label == at and r.source_label in standing[hop - 1]
            ]
            relations.append((named(hop, at), together(ways)))
    held = {n for n, _ in relations}
    reaching: dict[str, Any] = {}
    for at in sorted(ends):
        width = range(len(key_names(lm.nodes[at])) if at in lm.nodes else 0)
        whole = [
            exp.select(
                *(_col(f"__s{i}", "t") for i in range(len(key_names(start)))),
                *(_col(f"__k{i}", "t") for i in width),
                *(_col(n, "t") for n in (carried[at] if at in carried else ())),
                _as(exp.Literal.number(hop), HOPS),
                *([_col(NODES, "t"), _col(RELS, "t")] if trail is not None else []),
            ).from_(_of(named(hop, at), "t"))
            for hop in range(least, most + 1)
            if at in standing[hop] and named(hop, at) in held
        ]
        if whole:
            reaching[at] = together(whole)
    return WrittenWalk(tuple(relations), reaching, start, trail is not None)
