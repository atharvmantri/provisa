# Copyright (c) 2026 Kenneth Stott
# Canary: bd616533-df64-47c1-96b3-474863c09332
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What the names of a ``GRAPH_TABLE`` stand for (REQ-2515): a graph, a label, a relationship, a
property. Each is spelled as SQL spells it and found in the label map every graph language reads
(gql.label_map), by the one rule a node's labels are resolved by (translator.resolve_node_type)."""

# Requirements: REQ-2515

from __future__ import annotations

from collections.abc import Iterable, Mapping

import sqlglot.expressions as exp

from provisa.compiler.cte_utils import registered_spelling
from provisa.compiler.ontology_classes import is_class_table_id
from provisa.gql.label_map import CypherLabelMap, NodeMapping, RelationshipMapping
from provisa.gql.translator import resolve_node_type
from provisa.transpiler.graph_table import GraphTableRefused
from provisa.transpiler.sqlglot_nodes import GraphLabel, GraphLabelOr, GraphName

#: The graph ready made from the registered model: every table a node, every registered
#: relationship an edge. It is looked up among graphs alone, so no table's name is ever read as it,
#: nor it as a table's.
MODEL_GRAPH = "provisa_graph"


def written(identifiers: Iterable[exp.Expr]) -> str:
    """A name as the statement writes it, for a refusal."""
    return ".".join(i.name for i in identifiers)


def refuse_other_graph(name: GraphName) -> None:
    """Refuse a graph that is not there: the ready-made one is the only one there is."""
    parts = [name.args[part] for part in ("db", "this") if name.args.get(part) is not None]
    if len(parts) == 1 and registered_spelling(parts[0], (MODEL_GRAPH,)):
        return
    raise GraphTableRefused(
        f"there is no property graph {written(parts)!r}; the registered model is the graph "
        f"{MODEL_GRAPH}"
    )


class Names:
    """The names of one role's graph. ``graph``: its label map; ``addresses``: each table's SQL
    schema and name (``NamesTable.sql_address``) by its id."""

    def __init__(self, graph: CypherLabelMap, addresses: Mapping[int, tuple[str, str]]) -> None:
        self.graph = graph
        self._sql = graph.sql_named(addresses)

    def label_of(self, node_type: str) -> str:
        return self._sql.nodes[node_type].label

    # ---- nodes

    def free_types(self) -> list[str]:
        """The node types a node of no label may be: every table's. An ontology Class holds rows of
        the tables grounded in it, which are nodes already."""
        return [t for t in self.graph.nodes if self.free_end(t)]

    def free_end(self, node_type: str) -> bool:
        """Whether a node of no label may be of ``node_type``."""
        nm = self.graph.nodes[node_type]
        return (
            not is_class_table_id(nm.table_id)
            and not nm.traversal_only
            and self.graph.free_end_reads(node_type)
        )

    def node_types(self, label: exp.Expr | None) -> list[str] | None:
        """The node types a node pattern's label expression admits; None where it names none."""
        if label is None or (isinstance(label, GraphLabel) and not label.expressions):
            return None
        options = label.expressions if isinstance(label, GraphLabelOr) else [label]
        found = [self._labelled(option) for option in options]
        if len(options) > 1:
            for option, types in zip(options, found, strict=True):
                if any(is_class_table_id(self.graph.nodes[t].table_id) for t in types):
                    raise GraphTableRefused(
                        f"the label {written(option.expressions)} is of an ontology Class, whose "
                        "rows other labels may hold too; a row is one node, so it is not read "
                        "beside another label: name it alone"
                    )
        return list(dict.fromkeys(t for types in found for t in types))

    def _labelled(self, label: exp.Expr) -> list[str]:
        """The node types one label names: a table's, a domain's or a Class's."""
        said = label.expressions
        domains = registered_spelling(said[0], self._sql.domains)
        if len(said) == 2 and domains is not None:
            held = {self._sql.nodes[t].table_label for t in self._sql.domains[domains]}
            table = registered_spelling(said[1], held)
            if table is not None:
                return self._resolved([domains, table])
        elif len(said) == 1:
            table = registered_spelling(said[0], self._sql.nodes_by_table)
            if table is not None and domains is not None:
                raise GraphTableRefused(
                    f"the label {written(said)} names a table and a domain; write the table as "
                    "domain.table"
                )
            if table is not None or domains is not None:
                return self._resolved([table or domains])  # type: ignore[list-item]
        raise GraphTableRefused(
            f"the label {written(said)} names no table, domain or ontology Class of this graph"
        )

    def _resolved(self, labels: list[str]) -> list[str]:
        held, node_type, domain = resolve_node_type(labels, self._sql)
        if node_type is not None:
            return [node_type]
        types = held.domains[domain or ""]
        if domain not in self._sql.domains:
            tables = ", ".join(sorted(self.label_of(t) for t in types))
            raise GraphTableRefused(
                f"the label {labels[0]} names several tables ({tables}); write its domain too"
            )
        # A table read by arguments has no rows of its own that a domain could find.
        return [t for t in types if held.end_reads(t)]

    def node_property(self, nm: NodeMapping, name: exp.Expr) -> str | None:
        """The property of ``nm`` the graph keeps the SQL column ``name`` as; None where it has
        none. A parameter of its table is one, by any name it is bound under (REQ-1986)."""
        columns = {column: prop for prop, column in nm.properties.items()}
        column = registered_spelling(name, columns)
        if column is not None:
            return columns[column]
        return name.name if nm.parameter_column(name.name) is not None else None

    # ---- edges

    def relationships(self, label: exp.Expr | None) -> list[RelationshipMapping] | None:
        """The registered relationships an edge pattern's label expression admits; None where it
        names none."""
        if label is None or (isinstance(label, GraphLabel) and not label.expressions):
            return None
        options = label.expressions if isinstance(label, GraphLabelOr) else [label]
        found: list[RelationshipMapping] = []
        for option in options:
            said = option.expressions
            name = registered_spelling(said[0], self.graph.aliases) if len(said) == 1 else None
            if name is None:
                raise GraphTableRefused(
                    f"the label {written(said)} names no registered relationship of this graph"
                )
            found += [rm for rm in self.graph.aliases[name] if rm not in found]
        return found

    def free_relationships(self, named: frozenset[str]) -> list[RelationshipMapping]:
        """The registered relationships an edge of no label may be, each end a table of ``named``
        or one a node of no label may be. One that ties every row of a table to one row of another
        is an edge only where it is named."""
        return [
            rm
            for rm in self.graph.relationships.values()
            if not rm.constant_source
            and self.graph.wildcard_rel(rm, named)
            and all(e in named or self.free_end(e) for e in (rm.source_label, rm.target_label))
        ]

    def edge_property(self, rm: RelationshipMapping, name: exp.Expr) -> str | None:
        """The property of ``rm`` the graph keeps its junction's SQL column ``name`` as; None where
        it has none, as a relationship along a key has not."""
        if rm.via is None:
            return None
        columns = {rm.via.read_as(column): prop for prop, column in rm.via.attributes.items()}
        column = registered_spelling(name, columns)
        return None if column is None else columns[column]
