# Copyright (c) 2026 Kenneth Stott
# Canary: 25902043-d63b-4f2b-b8f0-e65306a65caa
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""shortestPath and allShortestPaths with a hop limit, searched one length at a time (REQ-603).

The search steps out from each end the statement narrows: ``*..4`` between two known people reads
two hops from each and joins them where they meet, not four hops from one. A step keeps a node only
when no shorter way reached it, so its cost follows the nodes near the ends, not the routes between
them. Each length answers only the pairs of ends no shorter one has; between one pair, a length is
not read once a shorter one is found.

Each step is a query of its own (a CTE that no CTE of itself reads), every hop the plain join of a
registered relationship, so governance reads it as it reads any hop.

A node has no shortest path to itself, as in Neo4j; ``*0..n`` answers it its path of no hops.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING, Any

import sqlglot.expressions as exp

from provisa.gql.expr_ast import Binary, CypherExpr, Property, Variable
from provisa.gql.ir import MatchStep
from provisa.gql.path_walk import _expressions, _json_list, reads_trail

if TYPE_CHECKING:
    from collections.abc import Iterator

    from provisa.gql.ir import MatchClause, RelPattern
    from provisa.gql.label_map import NodeMapping, RelationshipMapping
    from provisa.gql.path_functions import Trail

#: Marks a statement's CTE that does not read itself: a WITH of such alone is not RECURSIVE.
PLAIN_CTE = "plain_cte"

#: The reads one search's steps may be written in: the hops each takes, and for each hop the nearer
#: steps it leaves out, so they grow by the square of the hop limit. This many take half a second to
#: compile; a search of more is the recursive walk's, which names each relationship once.
_MOST_READS = 180

_FUNCTIONS = frozenset({"shortestpath", "allshortestpaths"})


def reads_itself(walk: exp.Expression) -> bool:  # pyright: ignore[reportPrivateImportUsage]  # lib omits __all__
    """Whether a walk's CTE is recursive: every one is, but a step of a search by length."""
    return not walk.meta.get(PLAIN_CTE)


def _col(name: str, table: str) -> exp.Column:
    return exp.Column(
        this=exp.Identifier(this=name, quoted=name in ("nodes", "rels")),
        table=exp.Identifier(this=table),
    )


def _as(value: Any, name: str) -> Any:
    return exp.alias_(value, name, quoted=name in ("nodes", "rels"))


def _eq(left: Any, right: Any) -> exp.EQ:
    return exp.EQ(this=left, expression=right)


def _read(cte: str, alias: str) -> Any:
    return exp.alias_(exp.Table(this=exp.Identifier(this=cte)), alias, table=True)


def _none_in(cte: str, *conditions: exp.Expression) -> exp.Not:  # pyright: ignore[reportPrivateImportUsage]  # lib omits __all__
    held = exp.select(exp.Literal.number(1)).from_(_read(cte, "_s"))
    return exp.Not(this=exp.Exists(this=held.where(*conditions) if conditions else held))


def _joined(before: Any, after: Any) -> Any:
    return exp.ArrayConcat(null_propagation=False, this=before, expressions=[after])


def _union(queries: list[exp.Select]) -> Any:
    result: Any = queries[0]
    for query in queries[1:]:
        result = exp.Union(this=result, expression=query, distinct=False)
    return result


def _reads(value: object, names: set[str]) -> bool:
    return any(isinstance(e, Variable) and e.name in names for e in _expressions(value))


def _names_one(where: Any, var: str | None, nm: NodeMapping) -> bool:
    """Whether ``where`` holds ``var``'s key to one value, so the search has one such end."""
    from provisa.gql.path_functions import _conjuncts, _on_start_alone

    if var is None or where is None or len(nm.key_columns) > 1:
        return False

    def is_key(side: CypherExpr) -> bool:
        return (
            isinstance(side, Property)
            and isinstance(side.obj, Variable)
            and side.obj.name == var
            and nm.properties.get(side.name) == nm.id_column
        )

    return any(
        isinstance(c, Binary)
        and c.op == "="
        and is_key(c.left) != is_key(c.right)
        and _on_start_alone(c, var)
        and not isinstance(c.right if is_key(c.left) else c.left, Property)
        for c in _conjuncts(where.expression)
    )


def _labels_by_step(start: str, rels: list[RelationshipMapping], steps: int) -> list[set[str]]:
    """The labels a walk from ``start`` can be at after each number of hops."""
    at = [{start}]
    for _ in range(steps):
        at.append({r.target_label for r in rels if r.source_label in at[-1]})
    return at


@dataclasses.dataclass
class _Side:
    """The steps out from one end. A step is a CTE for each label it can be at, so a column of
    keys is one table's: one row per way to a node that many hops from the end and no nearer, of
    ``end_id``, ``cur_id`` and with a ``trail`` the path's nodes and relationships so far."""

    name: str
    start: NodeMapping
    seed_filter: Any
    rels: list[RelationshipMapping]
    against_stored: frozenset[int]
    trail: Trail | None
    #: Whether the trail holds the node each step reaches, or only those before it: where two
    #: sides meet, the node is one of the path's nodes, not two.
    holds_reached: bool
    #: The labels each step can be at from which the other end is within the hops left.
    at: list[set[str]]

    def step(self, n: int, label: str) -> str:
        labels = sorted(self.at[n])
        return f"{self.name}{n}" if len(labels) == 1 else f"{self.name}{n}_{labels.index(label)}"


def _key(nm: NodeMapping, alias: str) -> Any:
    from provisa.gql.path_functions import PathFunctionsMixin

    return PathFunctionsMixin._path_key(nm, alias, len(nm.key_columns) > 1)


def _table(nm: NodeMapping, alias: str) -> Any:
    return exp.alias_(
        exp.Table(
            this=exp.Identifier(this=nm.sql_table_name, quoted=True),
            db=exp.Identifier(this=nm.schema_name, quoted=True),
            catalog=exp.Identifier(this=nm.catalog_name, quoted=True),
        ),
        alias,
        table=True,
    )


def _by(ways: int) -> Any:
    """What tells one way from another: the node it comes by, as text where those are of several
    labels, whose keys may be of several types."""
    came = _col("cur_id", "_a")
    return _as(came if ways == 1 else exp.cast(came, "VARCHAR"), "_by")


@dataclasses.dataclass
class _Search:
    translator: Any
    #: Every shortest path of a pair (allShortestPaths), or one of them.
    every: bool
    ctes: list[tuple[str, Any]] = dataclasses.field(default_factory=list)
    #: The hops into each step, by its CTE's name.
    into: dict[str, Any] = dataclasses.field(default_factory=dict)

    def reads(self, side: _Side, count: int) -> Iterator[int]:
        """What each of ``side``'s steps up to ``count`` reads, told before any is written."""
        from provisa.gql.path_functions import _one_hop_per_junction

        for n, label in ((n, label) for n in range(1, count + 1) for label in sorted(side.at[n])):
            taken = [
                r for r in side.rels if r.target_label == label and r.source_label in side.at[n - 1]
            ]
            hops = _one_hop_per_junction(taken, frozenset(), side.against_stored)
            self.into[side.step(n, label)] = hops
            yield len(hops.rels) * (1 + sum(label in side.at[before] for before in range(n)))

    def add(self, name: str, rows: Any, by: tuple[str, ...], keep: tuple[str, ...]) -> None:
        """``rows`` as the CTE ``name``: every one, or one for each value of ``by``."""
        if not self.every:
            numbered = exp.select(
                exp.Star(),
                exp.alias_(
                    exp.Window(
                        this=exp.RowNumber(),
                        partition_by=[_col(c, "_w") for c in by],
                        order=exp.Order(expressions=[exp.Ordered(this=_col("_by", "_w"))]),
                    ),
                    "_n",
                ),
            ).from_(exp.alias_(exp.Subquery(this=rows), "_w", table=True))
            rows = (
                exp.select(*(_col(c, "_r") for c in keep))
                .from_(exp.alias_(exp.Subquery(this=numbered), "_r", table=True))
                .where(_eq(_col("_n", "_r"), exp.Literal.number(1)))
            )
        self.ctes.append((name, rows))

    def walk(self, side: _Side, count: int) -> None:
        """Write ``side``'s steps, up to ``count``."""
        from provisa.gql.select_builder import node_json

        seed = exp.select(
            _as(_key(side.start, "_seed"), "end_id"), _as(_key(side.start, "_seed"), "cur_id")
        ).from_(_table(side.start, "_seed"))
        if side.seed_filter is not None:
            seed.where(side.seed_filter.copy(), copy=False)
        columns: tuple[str, ...] = ("end_id", "cur_id")
        if side.trail is not None:
            held = [node_json("_seed", side.start)] if side.holds_reached else []
            seed.select(_as(_json_list(held), "nodes"), _as(_json_list([]), "rels"), copy=False)
            columns += ("nodes", "rels")
        self.ctes.append((side.step(0, side.start.type_name), seed))
        for n, label in ((n, label) for n in range(1, count + 1) for label in sorted(side.at[n])):
            hops = self.into[side.step(n, label)]
            sources = len({r.source_label for r in hops.rels})
            rows = _union([self.way(side, n, rel, hops, sources) for rel in hops.rels])
            self.add(side.step(n, label), rows, ("end_id", "cur_id"), columns)

    def way(self, side: _Side, n: int, rel: RelationshipMapping, hops: Any, sources: int) -> Any:
        """The rows of ``side``'s step ``n`` that come by ``rel``."""
        from provisa.gql.path_functions import _apply_hop, _hop_objects, _trail_with
        from provisa.gql.select_builder import node_json

        nodes = self.translator._lm.nodes
        near, far = nodes[rel.source_label], nodes[rel.target_label]
        way = (
            exp.select(_col("end_id", "_a"), _as(_key(far, "_nxt"), "cur_id"))
            .from_(_read(side.step(n - 1, rel.source_label), "_a"))
            .join(
                _table(near, "_cur"),
                on=_eq(_key(near, "_cur"), _col("cur_id", "_a")),
                join_type="INNER",
                copy=False,
            )
        )
        way = _apply_hop(way, rel, "_cur", far, "_nxt", _table(far, "_nxt"))
        for before in range(n):
            # A node reached in fewer hops is on no shortest path at this many.
            if rel.target_label in side.at[before]:
                nearer = _none_in(
                    side.step(before, rel.target_label),
                    _eq(_col("end_id", "_s"), _col("end_id", "_a")),
                    _eq(_col("cur_id", "_s"), _key(far, "_nxt")),
                )
                way.where(nearer, copy=False)
        if side.trail is not None:
            reached, edge = _hop_objects(
                rel,
                hops.type_of(rel),
                "_cur",
                near,
                far,
                id(rel) in hops.against_stored,
                self.translator._one_shape,
            )
            node = reached if side.holds_reached else node_json("_cur", near)
            way.select(
                _as(_trail_with(_col("nodes", "_a"), node, side.trail), "nodes"),
                _as(_trail_with(_col("rels", "_a"), edge, side.trail), "rels"),
                copy=False,
            )
        return way if self.every else way.select(_by(sources), copy=False)


def shortest_by_length(
    translator: Any,
    clause: MatchClause,
    function: str,
    rel: RelPattern | None,
    ends: tuple[tuple[str | None, NodeMapping], tuple[str | None, NodeMapping]],
    rels: list[RelationshipMapping],
    backward: frozenset[int],
    hops: tuple[int, int],
    against_walk: bool,
    end_held: bool,
) -> tuple[exp.Expression, list[dict]] | None:  # pyright: ignore[reportPrivateImportUsage]  # lib omits __all__
    """The statement's rows of a shortest path search from ``ends[0]`` to ``ends[1]`` over
    ``rels`` (``backward``: the ids of those walked against their stored way), of ``hops`` (least,
    most). ``end_held``: an earlier clause holds ``ends[1]``'s row.

    None where the recursive walk answers it instead: a condition on the path or its
    relationships, which a longer path may meet and the shortest not; neither end narrowed; one
    node named as both ends; or a search of more reads than ``_MOST_READS``, which is told before any
    of it is written."""
    from provisa.gql.path_functions import _far_alias, _reversed

    t = translator
    (src_var, src_nm), (tgt_var, tgt_nm) = ends
    least, most = hops
    if function.lower() not in _FUNCTIONS or least > 1 or not 1 <= most <= _MOST_READS:
        return None
    if src_var is not None and src_var == tgt_var:
        return None
    of_path = {n for n in (clause.variable, rel.variable if rel is not None else None) if n}
    where = t._stage_where
    conditions = [s.where for s in t._ast.pipeline if isinstance(s, MatchStep)]
    rel_named = rel is not None and rel.variable is not None
    if _reads([where, *conditions], of_path):
        return None
    src_filter, tgt_filter = t._seed_filter(src_var), t._seed_filter(tgt_var)
    if src_filter is None and tgt_filter is None:
        return None
    rels = [r for r in rels if r.source_label in t._lm.nodes and r.target_label in t._lm.nodes]
    back = [_reversed(r) for r in rels]
    from_src = _labels_by_step(src_nm.type_name, rels, most)
    from_tgt = _labels_by_step(tgt_nm.type_name, back, most)

    def useful(at: list[set[str]], other: list[set[str]]) -> list[set[str]]:
        # At a label the other end is within the hops left of, whatever way the search takes.
        return [labels & set().union(*other[: most - n + 1]) for n, labels in enumerate(at)]

    src_at, tgt_at = useful(from_src, from_tgt), useful(from_tgt, from_src)
    if not src_at[0] or not tgt_at[0]:
        return None  # no relationships lead from the one label to the other in so many hops
    walks = sum(1 for name, _ in t._recursive_ctes if name.startswith("_traverse_"))
    walk = "_t" if walks == 0 else f"_t{walks + 1}"
    name = f"_traverse_{src_var or src_nm.type_name.lower()}"
    if any(held == name for held, _ in t._recursive_ctes):
        name = f"{name}{walk}"
    in_order: Trail = "prepend" if against_walk else "append"
    reverse: Trail = "append" if against_walk else "prepend"
    # The nodes and relationships are carried only where the statement reads them; its length is
    # the walk's own hops (expr_context).
    named = clause.variable is not None and (
        rel_named or any(reads_trail(held, clause.variable) for held in t._reads())
    )
    search = _Search(t, function.lower() == "allshortestpaths")
    from_start = _Side(
        name=f"_near{walk}_",
        start=src_nm,
        seed_filter=src_filter,
        rels=rels,
        against_stored=frozenset(id(r) for r in rels if id(r) in backward),
        trail=in_order if named else None,
        holds_reached=True,
        at=src_at,
    )
    from_end = _Side(
        name=f"_far{walk}_",
        start=tgt_nm,
        seed_filter=tgt_filter,
        rels=back,
        against_stored=frozenset(
            id(b) for b, r in zip(back, rels, strict=True) if id(r) not in backward
        ),
        trail=reverse if named else None,
        holds_reached=src_filter is None,
        at=tgt_at,
    )
    both = src_filter is not None and tgt_filter is not None
    if both:
        steps = [(from_start, (most + 1) // 2), (from_end, most // 2)]
        meets = [sorted(src_at[(n + 1) // 2] & tgt_at[n // 2]) for n in range(most + 1)]
    else:
        steps = [(from_start if tgt_filter is None else from_end, most)]
        meets = []
    reads = 0
    for more in itertools.chain(*(search.reads(side, count) for side, count in steps)):
        reads += more
        if reads > _MOST_READS:
            return None
    for side, count in steps:
        search.walk(side, count)
    columns = ("src_id", "cur_id", "hops", *(("nodes", "rels") if named else ()))
    answers: list[exp.Select] = []
    if both:
        one_pair = _names_one(where, src_var, src_nm) and _names_one(where, tgt_var, tgt_nm)
        halves = [("_a", "_b"), ("_b", "_a")][against_walk]
        found: list[str] = []
        for length, meet in enumerate(meets):
            i, j = (length + 1) // 2, length // 2
            ways = []
            for label in meet:
                way = (
                    exp.select(
                        _as(_col("end_id", "_a"), "src_id"),
                        _as(_col("end_id", "_b"), "cur_id"),
                        _as(exp.Literal.number(length), "hops"),
                    )
                    .from_(_read(from_start.step(i, label), "_a"))
                    .join(
                        _read(from_end.step(j, label), "_b"),
                        on=_eq(_col("cur_id", "_b"), _col("cur_id", "_a")),
                        join_type="INNER",
                        copy=False,
                    )
                )
                for shorter in found:
                    pair = (
                        _eq(_col("src_id", "_s"), _col("end_id", "_a")),
                        _eq(_col("cur_id", "_s"), _col("end_id", "_b")),
                    )
                    way.where(_none_in(shorter, *(() if one_pair else pair)), copy=False)
                if named:
                    way.select(
                        *(
                            _as(_joined(*(_col(c, h) for h in halves)), c)
                            for c in ("nodes", "rels")
                        ),
                        copy=False,
                    )
                ways.append(way if search.every else way.select(_by(len(meet)), copy=False))
            if not ways:
                continue
            met = f"_met{walk}_{length}"
            search.add(met, _union(ways), ("src_id", "cur_id"), columns)
            found.append(met)
            if length >= least:
                answers.append(
                    exp.select(*(_col(c, "_m") for c in columns)).from_(_read(met, "_m"))
                )
    else:
        side, other = (from_start, tgt_nm) if tgt_filter is None else (from_end, src_nm)
        start, end = ("end_id", "cur_id") if side is from_start else ("cur_id", "end_id")
        answers = [
            exp.select(
                _as(_col(start, "_m"), "src_id"),
                _as(_col(end, "_m"), "cur_id"),
                _as(exp.Literal.number(length), "hops"),
                *((_col("nodes", "_m"), _col("rels", "_m")) if named else ()),
            ).from_(_read(side.step(length, other.type_name), "_m"))
            for length in range(least, most + 1)
            if other.type_name in side.at[length]
        ]
    if not answers:
        return None
    search.ctes.append((name, _union(answers)))
    for cte, query in search.ctes:
        query.meta[PLAIN_CTE] = True
        t._recursive_ctes.append((cte, query))

    src_alias = src_var or src_nm.table_name
    tgt_alias = tgt_var or _far_alias(tgt_nm, src_alias)
    join_type = "LEFT" if clause.optional else "INNER"
    met_at = _eq(_col("src_id", walk), _key(src_nm, src_alias))
    to_end = _eq(_key(tgt_nm, tgt_alias), _col("cur_id", walk))
    if end_held:
        # The far end is a row the statement holds: the path is one to that row.
        met_at = exp.and_(met_at, to_end)
    joins = [{"table": _read(name, walk), "on": met_at, "join_type": join_type}]
    if not end_held:
        joins.append({"table": _table(tgt_nm, tgt_alias), "on": to_end, "join_type": join_type})
    if clause.variable is not None:
        t._walk_hops[clause.variable] = exp.Column(
            this=exp.Identifier(this="hops", quoted=True), table=exp.Identifier(this=walk)
        )
    if named:
        t._walk_trails[clause.variable] = (_col("nodes", walk), _col("rels", walk))
    return _table(src_nm, src_alias), joins
