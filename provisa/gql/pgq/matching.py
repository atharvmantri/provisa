# Copyright (c) 2026 Kenneth Stott
# Canary: 1b83d8a8-bb7c-4f2b-a2fa-fbdfaf10a8c0
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""The ways a pattern of ``GRAPH_TABLE`` stands for tables and relationships of the graph
(REQ-2515).

A label may admit several tables, a relationship's name several relationships, and an edge written
with no arrow either direction, so a pattern stands for one join of tables for each way its elements
can be told: a :class:`Match`. No two ways find one match, so the rows of the pattern are the rows of
each way, one after the other.

What the standard says of a pattern of fixed length holds here:

- Every element that shares a variable is one element: its labels must all hold, and an edge
  written twice ties the nodes at its ends.
- Nothing keeps one edge from standing for two edge patterns: that is the match mode REPEATABLE
  ELEMENTS, which a statement that names none has.
- An arrow is matched along the relationship as it is registered, from its source to its target.
"""

# Requirements: REQ-2515

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field

import sqlglot.expressions as exp

from provisa.compiler.cte_utils import folded_identifier
from provisa.gql.label_map import RelationshipMapping
from provisa.gql.pgq.names import Names
from provisa.transpiler.graph_table import ANY, LEFT, RIGHT, GraphTableRefused
from provisa.transpiler.sqlglot_nodes import GraphEdge, GraphNode, GraphTable


@dataclass
class Hop:
    """One edge pattern: the edge's name, the node patterns to its left and right, its direction."""

    edge: str
    left: str
    right: str
    direction: str


@dataclass
class Pattern:
    """The elements of a statement's pattern by name: a variable's own (its text folded as SQL folds
    it), a pattern's with none one no variable can have (it holds a space). ``nodes`` and ``edges``
    hold what each one's labels admit, None where no occurrence names one."""

    nodes: dict[str, list[str] | None] = field(default_factory=dict)
    edges: dict[str, list[RelationshipMapping] | None] = field(default_factory=dict)
    hops: list[Hop] = field(default_factory=list)
    conditions: list[exp.Expr] = field(default_factory=list)


@dataclass
class Edge:
    """An edge of a match: a relationship from the node ``source`` to the node ``target``."""

    relationship: RelationshipMapping
    source: str
    target: str


@dataclass
class Match:
    """One way a pattern matches. ``nodes``: the table (node type) of each node; ``same``: the node
    each node pattern's name stands for, two names one node where one edge written twice ends at
    both; ``no_loops``: the edges that do not run from a row to itself."""

    nodes: dict[str, str]
    edges: dict[str, Edge]
    same: dict[str, str]
    no_loops: list[str]

    def node(self, name: str) -> str:
        while self.same.get(name, name) != name:
            name = self.same[name]
        return name


def read(table: GraphTable, names: Names) -> Pattern:
    """The pattern ``table`` writes, each label resolved."""
    pattern = Pattern()
    unnamed = itertools.count(1)
    for path in table.expressions:
        said: list[str] = []
        for element in path.expressions:
            variable = element.args.get("this")
            name = f"element {next(unnamed)}" if variable is None else folded_identifier(variable)
            said.append(name)
            if element.args.get("where") is not None:
                pattern.conditions.append(element.args["where"])
            label = element.args.get("label")
            if isinstance(element, GraphNode):
                _held(pattern.nodes, name, names.node_types(label), pattern.edges)
            else:
                _held(pattern.edges, name, names.relationships(label), pattern.nodes)
        for i, element in enumerate(path.expressions):
            if isinstance(element, GraphEdge):
                pattern.hops.append(
                    Hop(said[i], said[i - 1], said[i + 1], element.text("direction"))
                )
    if table.args.get("where") is not None:
        pattern.conditions.append(table.args["where"])
    return pattern


def _held(held: dict, name: str, admitted: list | None, others: dict) -> None:
    """Hold what one more occurrence of ``name`` admits: every occurrence is the one element."""
    if name in others:
        raise GraphTableRefused(f"the variable {name} names a node and an edge")
    before = held.get(name)
    if before is not None and admitted is not None:
        admitted = [a for a in admitted if a in before]
    held[name] = before if admitted is None else admitted


def matches(pattern: Pattern, names: Names) -> Iterator[Match]:
    """Each way ``pattern`` matches, in one order."""
    yield from _hopped(pattern, names, 0, Match({}, {}, {}, []))


def _hopped(pattern: Pattern, names: Names, at: int, match: Match) -> Iterator[Match]:
    if at == len(pattern.hops):
        yield from _alone(pattern, names, match)
        return
    hop = pattern.hops[at]
    taken = match.edges.get(hop.edge)
    for relationship in (
        _relationships(pattern, names, hop) if taken is None else [taken.relationship]
    ):
        for direction in (RIGHT, LEFT):
            if hop.direction not in (direction, ANY):
                continue
            source, target = (hop.left, hop.right) if direction == RIGHT else (hop.right, hop.left)
            found = Match(
                dict(match.nodes), dict(match.edges), dict(match.same), list(match.no_loops)
            )
            if not (
                _typed(pattern, names, found, source, relationship.source_label)
                and _typed(pattern, names, found, target, relationship.target_label)
            ):
                continue
            if taken is None:
                found.edges[hop.edge] = Edge(relationship, source, target)
            else:
                _one(found, taken.source, source)
                _one(found, taken.target, target)
            if hop.direction == ANY and direction == LEFT:
                # An edge from a node to itself, read either way, is one match.
                if found.node(source) == found.node(target):
                    continue
                if relationship.source_label == relationship.target_label:
                    found.no_loops.append(hop.edge)
            yield from _hopped(pattern, names, at + 1, found)


def _relationships(pattern: Pattern, names: Names, hop: Hop) -> list[RelationshipMapping]:
    admitted = pattern.edges[hop.edge]
    if admitted is not None:
        return admitted
    ends = (pattern.nodes[hop.left], pattern.nodes[hop.right])
    return names.free_relationships(frozenset(t for types in ends for t in types or ()))


def _typed(pattern: Pattern, names: Names, match: Match, name: str, node_type: str) -> bool:
    """Whether the node ``name`` may be of ``node_type``, which it is from then on."""
    node = match.node(name)
    if node in match.nodes:
        return match.nodes[node] == node_type
    admitted = pattern.nodes[name]
    if admitted is None:
        # The table at the end of a relationship a pattern names is read by the role's rights.
        if not names.graph.free_end_reads(node_type):
            return False
    elif node_type not in admitted:
        return False
    match.nodes[node] = node_type
    return True


def _one(match: Match, name: str, other: str) -> None:
    """Make the nodes ``name`` and ``other``, of one table, one node."""
    kept, gone = match.node(name), match.node(other)
    if kept != gone:
        match.same[gone] = kept
        del match.nodes[gone]


def _alone(pattern: Pattern, names: Names, match: Match) -> Iterator[Match]:
    """``match`` with each node no edge of the pattern touches of every table it may be of."""
    alone = [n for n in pattern.nodes if match.node(n) not in match.nodes]
    options = [names.free_types() if (t := pattern.nodes[n]) is None else t for n in alone]
    for types in itertools.product(*options):
        yield Match(
            {**match.nodes, **dict(zip(alone, types, strict=True))},
            match.edges,
            match.same,
            match.no_loops,
        )
