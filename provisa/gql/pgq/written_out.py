# Copyright (c) 2026 Kenneth Stott
# Canary: 1578a07c-f655-45d9-aff5-418d1b2d62bf
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A ``GRAPH_TABLE`` replaced by the joins it stands for (REQ-2515).

Each way its pattern matches (``matching``) is a statement of the graph IR that returns the
properties read, lowered by the back end Cypher and SPARQL are lowered by (gql.translator): that
gives the tables, the conditions joining them and each property's column. The statement's own
conditions and columns are SQL and stay the nodes they were read as: each property in them becomes
its column. Every way is a SELECT, the ways a UNION ALL, and the whole a derived table standing where
the GRAPH_TABLE stood, before the statement is governed: it is governed, routed and run as the same
joins written by hand are, and no engine is sent a graph.
"""

# Requirements: REQ-2515

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING, Any

import sqlglot
import sqlglot.expressions as exp

from provisa.compiler.cte_utils import folded_identifier
from provisa.compiler.names_table import context_names
from provisa.compiler.sql_rewrite import make_semantic_sql
from provisa.compiler.sql_types import key_list
from provisa.compiler.sql_validator import built_as_read
from provisa.core import settings_registry
from provisa.gql.expr_ast import Literal, Property, Variable
from provisa.gql.ir import (
    CypherAST,
    MatchClause,
    MatchStep,
    NodePattern,
    PathPattern,
    RelPattern,
    ReturnClause,
    ReturnItem,
)
from provisa.gql.label_map import CypherLabelMap, RelationshipMapping
from provisa.gql.pgq.matching import Edge, Match, Pattern, matches, read
from provisa.gql.pgq.names import Names, refuse_other_graph
from provisa.gql.translator import cypher_to_sql
from provisa.gql.translator_helpers import via_alias_for
from provisa.gql.translator_union import attribute_type, union_type
from provisa.transpiler.graph_table import GraphTableRefused, not_served
from provisa.transpiler.sqlglot_nodes import GraphTable

if TYPE_CHECKING:
    from provisa.compiler.sql_types import CompilationContext

#: The parts of an item of FROM a derived table holds as a table does.
_KEPT = ("alias", "joins", "laterals", "pivots", "sample")
#: A property of a pattern's element: (the element's name, the name the statement reads it by).
Read = tuple[str, str]


def mentions(text: str) -> bool:
    """Whether ``text`` may hold a GRAPH_TABLE."""
    return "graph_table" in text.lower()


def refuse_left(tree: exp.Expr) -> None:
    """Refuse ``tree`` where a GRAPH_TABLE is still in it: no engine is sent one."""
    if tree.find(GraphTable) is not None:
        raise GraphTableRefused("write it as an item of FROM: FROM GRAPH_TABLE (...) AS name")


def plain_definition(sql: str, graph: CypherLabelMap, ctx: CompilationContext) -> str:
    """A view's definition with each GRAPH_TABLE in it as the joins it stands for over ``graph``, its
    author's, as :func:`rewrite` takes it. Who reads the view is governed on those joins, as on a
    view that has them written by hand."""
    # REQ-913: admin-rule -- a view's definition is the administrator's, read once where it is saved.
    tree = sqlglot.parse_one(sql, read="postgres")
    return tree.sql(dialect="postgres") if rewrite(tree, graph, ctx) else sql


def rewrite(tree: exp.Expr, graph: CypherLabelMap, ctx: CompilationContext) -> bool:
    """Replace each GRAPH_TABLE of ``tree`` by the derived table it stands for, in place; whether
    there was any. ``graph`` and ``ctx``: the label map and the model of whoever reads it."""
    found = list(tree.find_all(GraphTable))
    if not found:
        return False
    table_names = context_names(ctx)
    names = Names(graph, _Addresses(table_names))
    for table in found:
        item = table.parent
        if not isinstance(item, (exp.Table, exp.Lateral)) or item.this is not table:
            refuse_left(tree)
        assert item is not None
        other = [p for p, value in item.args.items() if value and p not in ("this", *_KEPT)]
        if other:
            not_served(f"{other[0].upper()} after it")
        derived = exp.Subquery(this=_query(table, names, ctx))
        for part in _KEPT:
            if item.args.get(part):
                derived.set(part, item.args[part])
        if derived.args.get("alias") is None:
            derived.set("alias", exp.TableAlias(this=_free_name(item)))
        item.replace(derived)
    refuse_left(tree)
    return True


class _Addresses(Mapping[int, tuple[str, str]]):
    """Each table's SQL schema and name, read from the names table as it is asked for."""

    def __init__(self, names: Any) -> None:
        self._names = names

    def __getitem__(self, table_id: int) -> tuple[str, str]:
        return self._names.sql_address(table_id)

    def __iter__(self) -> Any:
        raise NotImplementedError("a table's address is asked for by its id")

    def __len__(self) -> int:
        raise NotImplementedError("a table's address is asked for by its id")


def _free_name(item: exp.Expr) -> exp.Identifier:
    """A name for a GRAPH_TABLE given none, as PostgreSQL names a function's rows for the function,
    told apart from the other items of its FROM."""
    select = item.find_ancestor(exp.Select)
    taken = {t.alias_or_name for t in (select or item).find_all(exp.Table, exp.Subquery)}
    name, n = "graph_table", 0
    while name in taken:
        n += 1
        name = f"graph_table_{n}"
    return exp.to_identifier(name)


# ---- one GRAPH_TABLE ---------------------------------------------------------------------------


def _query(table: GraphTable, names: Names, ctx: CompilationContext) -> exp.Query:
    refuse_other_graph(table.this)
    pattern = read(table, names)
    columns = _columns(table)
    reads = _reads(pattern, columns)
    limit = settings_registry.value("graph.union_limit")
    ways = list(islice(matches(pattern, names), limit + 1))
    if len(ways) > limit:
        raise GraphTableRefused(
            f"its pattern stands for more than {limit} joins, the limit graph.union_limit sets; "
            "name the labels of its nodes and edges"
        )
    held = _Properties(pattern, names, ways, reads)
    selects = [_select(way, pattern, columns, held, names.graph, ctx) for way in ways]
    if not selects:
        nothing = {of: held.null(of) for of in reads}
        return _projected(exp.select(), columns, [], nothing).where(exp.false())
    if len(selects) == 1:
        return selects[0]
    return exp.union(*selects, distinct=False, copy=False)


def _columns(table: GraphTable) -> list[exp.Alias]:
    """What COLUMNS answers, each named: by AS, or for a property written alone, by it."""
    columns: list[exp.Alias] = []
    for said in table.args["columns"]:
        if isinstance(said, exp.Alias):
            column = said
        elif isinstance(said, exp.Column) and isinstance(said.this, exp.Star):
            not_served("every property of an element (variable.*)")
        elif isinstance(said, exp.Column):
            column = exp.Alias(this=said.copy(), alias=said.this.copy())
        else:
            raise GraphTableRefused(
                f"the column {said.sql('postgres')} is no property written alone, so it has no "
                "name: give it one with AS"
            )
        columns.append(column)
    answered = [folded_identifier(c.args["alias"]) for c in columns]
    for name in answered:
        if answered.count(name) > 1:
            raise GraphTableRefused(f"two of its columns are named {name}; name one with AS")
    return columns


def _reads(pattern: Pattern, columns: list[exp.Alias]) -> dict[Read, exp.Expr]:
    """Each property the conditions and columns read, with the identifier it is written by."""
    reads: dict[Read, exp.Expr] = {}
    for said in [*pattern.conditions, *(c.this for c in columns)]:
        for part, why in (
            (exp.Query, "a subquery"),
            (exp.Window, "a window function"),
            (exp.AggFunc, "an aggregate, over a pattern of fixed length,"),
        ):
            if said.find(part) is not None:
                not_served(why)
        for column in said.find_all(exp.Column):
            of = column.args.get("table")
            element = None if of is None else folded_identifier(of)
            if column.args.get("db") is not None or of is None or element is None:
                name = folded_identifier(column.this)
                if element is None and (name in pattern.nodes or name in pattern.edges):
                    not_served(f"an element itself ({name}) as a value; read its properties, which")
                raise GraphTableRefused(
                    f"{column.sql('postgres')} is no property of its pattern: write variable.name"
                )
            if element not in pattern.nodes and element not in pattern.edges:
                raise GraphTableRefused(
                    f"{column.sql('postgres')} reads {of.name}, which is no variable of its "
                    "pattern; a column of the statement around it is not served here"
                )
            if isinstance(column.this, exp.Star):
                not_served("every property of an element (variable.*)")
            reads.setdefault(_read(column), column.this)
    return reads


def _read(column: exp.Column) -> Read:
    """The property ``column`` reads, by the names both it and its element are written by."""
    quoted = '"' if column.this.quoted else ""
    return folded_identifier(column.args["table"]), quoted + column.this.name


class _Properties:
    """The properties a GRAPH_TABLE reads, in every way its pattern matches: each has one type in
    them all, and is null where the element's table has none of its name."""

    def __init__(
        self, pattern: Pattern, names: Names, ways: list[Match], reads: Mapping[Read, exp.Expr]
    ) -> None:
        self._names = names
        self._types: dict[Read, exp.DataType | None] = {}
        self._cast: set[Read] = set()
        self.reads = reads
        for of, identifier in reads.items():
            element = of[0]
            if element in pattern.nodes:
                matched = list(dict.fromkeys(way.nodes[way.node(element)] for way in ways))
                labelled = pattern.nodes[element]
                admitted = (matched or names.free_types()) if labelled is None else labelled
                self._note_nodes(of, identifier, matched, admitted)
            else:
                found = [way.edges[element].relationship for way in ways]
                named = pattern.edges[element]
                every = list(names.graph.relationships.values())
                self._note_edges(
                    of, identifier, found, (found or every) if named is None else named
                )

    def _note_nodes(
        self, of: Read, identifier: exp.Expr, matched: list[str], admitted: list[str]
    ) -> None:
        graph = self._names.graph

        def holding(types: list[str]) -> dict[str, str]:
            read = {t: self._names.node_property(graph.nodes[t], identifier) for t in types}
            return {t: prop for t, prop in read.items() if prop is not None}

        self._refuse_none(of, identifier, holding(admitted))
        held = holding(matched) or holding(admitted)
        self._note(
            of,
            [union_type(p, [t for t in held if held[t] == p], graph) for p in set(held.values())],
            [dict(graph.nodes[t].property_types).get(prop) for t, prop in held.items()],
        )

    def _note_edges(
        self,
        of: Read,
        identifier: exp.Expr,
        matched: list[RelationshipMapping],
        admitted: list[RelationshipMapping],
    ) -> None:
        def holding(rels: list[RelationshipMapping]) -> list[tuple[RelationshipMapping, str]]:
            read = [(rm, self._names.edge_property(rm, identifier)) for rm in rels]
            return [(rm, prop) for rm, prop in read if prop is not None]

        self._refuse_none(of, identifier, holding(admitted))
        held = holding(matched) or holding(admitted)
        self._note(
            of,
            [attribute_type(p, [rm for rm, q in held if q == p]) for p in {q for _, q in held}],
            [dict(rm.via.attribute_types).get(prop) for rm, prop in held if rm.via is not None],
        )

    @staticmethod
    def _refuse_none(of: Read, identifier: exp.Expr, held: Any) -> None:
        if not held:
            raise GraphTableRefused(f"{of[0]} has no property {identifier.name}")

    def _note(self, of: Read, common: list[exp.DataType | None], registered: list) -> None:
        """Hold the one type of ``of``, None where its tables have none in common, and whether a
        value is written in it: where they register it as more than one."""
        self._types[of] = common[0] if all(kind == common[0] for kind in common) else None
        if len(set(registered)) > 1:
            self._cast.add(of)

    def null(self, of: Read) -> exp.Expr:
        """What ``of`` is where the element has no such property."""
        return exp.Cast(this=exp.null(), to=self._type(of))

    def value(self, of: Read, column: exp.Expr) -> exp.Expr:
        return exp.Cast(this=column, to=self._type(of)) if of in self._cast else column

    def _type(self, of: Read) -> exp.DataType:
        # REQ-2135: tables that register it as types of no common one read it as text, as Cypher.
        held = self._types.get(of)
        return exp.DataType.build("TEXT") if held is None else held.copy()

    def property_in(self, of: Read, way: Match) -> str | None:
        """The property of the graph ``of`` reads where the pattern matches as ``way``."""
        name = self.reads[of]
        if of[0] in way.edges:
            return self._names.edge_property(way.edges[of[0]].relationship, name)
        nm = self._names.graph.nodes[way.nodes[way.node(of[0])]]
        return self._names.node_property(nm, name)


# ---- one way it matches ------------------------------------------------------------------------


def _select(
    way: Match,
    pattern: Pattern,
    columns: list[exp.Alias],
    held: _Properties,
    graph: CypherLabelMap,
    ctx: CompilationContext,
) -> exp.Select:
    props = {of: held.property_in(of, way) for of in held.reads}
    variables = {name: f"n{i}" for i, name in enumerate(way.nodes)}
    edges = {name: f"e{i}" for i, name in enumerate(way.edges)}

    def variable(element: str) -> Variable:
        return Variable(edges[element] if element in edges else variables[way.node(element)])

    items = [
        ReturnItem(Property(variable(of[0]), prop), alias=f"p{i}")
        for i, (of, prop) in enumerate(props.items())
        if prop is not None
    ]
    statement = CypherAST(
        pipeline=[MatchStep(_clauses(way, variables, edges))],
        return_clause=ReturnClause(items or [ReturnItem(Literal(1, "number"), alias="nothing")]),
        order_by=[],
        skip=None,
        limit=None,
    )
    lowered, parameters, _elements = cypher_to_sql(
        statement, _of_this_way(way, edges, graph), {}, answers=False
    )
    if (
        not isinstance(lowered, exp.Select)
        or parameters
        or any(lowered.args.get(part) for part in ("with_", "group", "distinct", "limit"))
    ):
        raise AssertionError(f"a fixed pattern lowered to {lowered.sql('postgres')}")
    made = {item.alias: item.this for item in lowered.expressions}
    # Held as a parse of its text would hold it, as the statement it goes into is.
    lowered = built_as_read(make_semantic_sql(lowered, ctx))
    values = {
        of: held.null(of) if prop is None else held.value(of, made[f"p{i}"])
        for i, (of, prop) in enumerate(props.items())
    }
    conditions = [_filled(c, values) for c in pattern.conditions]
    for name in way.no_loops:
        edge = way.edges[name]
        ends = variables[way.node(edge.source)], variables[way.node(edge.target)]
        conditions.append(exp.not_(_a_loop(edge, edges[name], ends, graph)))
    return _projected(lowered, columns, conditions, values)


def _a_loop(edge: Edge, name: str, ends: tuple[str, str], graph: CypherLabelMap) -> exp.Expr:
    """That ``edge``, between nodes of one table, joins a row to itself. ``name`` and ``ends``: what
    the statement written out names the edge and the rows at its source and target.

    Told on one row, whose two keys are the same: of the ends, the one whose key may be another
    row's too, since the row holding the other is then this one and no other. A relationship's
    cardinality says which that is. A junction's row holds both keys, of one row where they name
    the table's own key."""
    rm = edge.relationship
    node = graph.nodes[rm.source_label]
    if rm.via is not None:
        key = set(key_list(rm.join_source_column))
        served = (
            rm.join_source_column == rm.join_target_column
            and node.key_readable
            and bool(node.pk_columns)
            and key >= set(node.pk_columns)
        )
        held, keys = via_alias_for(rm, name), (rm.via.source_reads, rm.via.target_reads)
    else:
        keys = (tuple(key_list(rm.source_read)), tuple(key_list(rm.target_read)))
        served = set(keys[0] + keys[1]) <= set(node.properties.values())
        held = ends[1] if rm.many else ends[0]
    if not served or rm.source_expr is not None or rm.target_expr is not None:
        raise GraphTableRefused(
            f"the edge {rm.rel_type} joins a table to itself on a key this role cannot compare, so "
            "read from either end a row joined to itself would be counted twice: give it an arrow"
        )
    return exp.and_(
        *(
            exp.EQ(
                this=exp.column(one, table=held, quoted=True),
                expression=exp.column(other, table=held, quoted=True),
            )
            for one, other in zip(*keys, strict=True)
        )
    )


def _projected(
    select: exp.Select,
    columns: list[exp.Alias],
    conditions: list[exp.Expr],
    values: Mapping[Read, exp.Expr],
) -> exp.Select:
    """``select`` answering ``columns`` of its rows that meet ``conditions``."""
    select.set(
        "expressions",
        [exp.Alias(this=_filled(c.this, values), alias=c.args["alias"].copy()) for c in columns],
    )
    return select.where(*conditions, copy=False) if conditions else select


def _filled(said: exp.Expr, values: Mapping[Read, exp.Expr]) -> exp.Expr:
    """A copy of the statement's own expression ``said`` with each property its value."""
    return said.transform(
        lambda node: values[_read(node)].copy() if isinstance(node, exp.Column) else node
    )


def _of_this_way(way: Match, edges: Mapping[str, str], graph: CypherLabelMap) -> CypherLabelMap:
    """``graph`` with each edge of ``way`` a relationship of a type of its own, so that a hop is the
    relationship it was told to be and no other between the same tables, matched along its
    direction. Which tables a reader may name is judged of the statement written out, as of any."""
    held = copy.copy(graph)
    held.nodes = {
        t: replace(nm, traversal_only=False) if nm.traversal_only else nm
        for t, nm in graph.nodes.items()
    }
    held.relationships = {
        edges[name]: replace(edge.relationship, rel_type=edges[name], directed=True)
        for name, edge in way.edges.items()
    }
    held.aliases = {rel_type: [rm] for rel_type, rm in held.relationships.items()}
    held.memo = {}
    return held


def _clauses(
    way: Match, variables: Mapping[str, str], edges: Mapping[str, str]
) -> list[MatchClause]:
    """A MATCH for each edge, so that one edge may be matched by two of them; each after the first
    starts from a node an earlier one matched, where one does."""

    def node(name: str) -> NodePattern:
        held = way.node(name)
        return NodePattern(variables[held], [way.nodes[held]], {})

    clauses: list[MatchClause] = []
    matched: set[str] = set()
    left = list(way.edges)
    while left:
        ends = {e: (way.node(way.edges[e].source), way.node(way.edges[e].target)) for e in left}
        name = next((e for e in left if matched & set(ends[e])), left[0])
        left.remove(name)
        source, target = ends[name]
        backward = bool(matched) and source not in matched and target in matched
        first, second = (target, source) if backward else (source, target)
        hop = RelPattern(edges[name], [edges[name]], None, None, "left" if backward else "right")
        clauses.append(MatchClause(PathPattern([node(first), node(second)], [hop]), None))
        matched |= {source, target}
    for name in way.nodes:
        if name not in matched:
            clauses.append(MatchClause(PathPattern([node(name)], []), None))
    return clauses
