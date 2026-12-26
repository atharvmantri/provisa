// Copyright (c) 2026 Kenneth Stott
// Canary: 54aa4032-3f65-4159-9eb5-4e639403b22a
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

/**
 * REQ-1586, REQ-2135: the query a pill dropped onto a graph frame expands into.
 *
 * The dropped label joins along the paths the shared path finder (dropPath.ts) gives, within the
 * selected domains, from the labels the query holds. At one hop, every relationship type joining it
 * to a label is its own hop, since one junction table backs several types at once (its
 * discriminator column names each edge) and answering with the first type found would draw one kind
 * of edge and hide the rest. Each label it joins is a UNION ALL part of its own, the query's rows
 * and paging whole in each, so the links of one never multiply or cut those of another. A query whose nodes have no label is first given its labels from the
 * schema (cypherEndpoints.ts), one MATCH per label pair, unioned; the path then joins each branch,
 * every branch returning the same columns.
 *
 * A drop that no path within the selected domains joins says so by name and changes nothing, as a
 * SPARQL frame's does: a parameterized table is never what a path adds.
 *
 * A relationship pill joins the relationships of its type to the nodes the query holds
 * (buildRelationshipDrop), its parts written the same way.
 *
 * Kept out of the page component so the pattern it writes can be read back in a test.
 */
import type { DropNotice, GNode } from "../components/graph/graph-model";
import type { SchemaRel } from "../components/graph/graph-schema-types";
import {
  MAX_SCHEMA_HOPS,
  shortestSchemaPaths,
  type SchemaStep,
} from "../components/graph/schemaPath";
import {
  dropPath,
  labelsRead,
  noDropPath,
  pathThrough,
  type PathScope,
} from "../components/graph/dropPath";
import {
  branchesOf,
  labelEndpoints,
  lastReturn,
  mayWrite,
  patternsOf,
} from "../components/graph/cypherEndpoints";

export interface DropExpansion {
  /** The rewritten query, before any native-filter WHERE clause is spliced in. */
  query: string;
  /** Every variable bound to the dropped label, one per hop of the path's last step. */
  targetVars: string[];
  /** What the drop says on its frame: that the result's endpoints were labelled. */
  notices: DropNotice[];
}

/** A drop that changes nothing, and why. */
export interface DropRefused {
  refused: DropNotice;
}

/** One UNION part a drop writes: a branch of the query, and the paths it adds from one variable. */
interface DropPart {
  branch: string;
  /** The word before it; none before the first. */
  join: string | undefined;
  from: DropStart | null;
}

/** The refusal of a drop no path within reach joins, by name. */
function noPath(name: string, held: readonly string[], hops: number | null): DropRefused {
  return { refused: noDropPath(name, held.join(", "), hops) };
}

/**
 * ``query`` with ``matchBlock`` (its OPTIONAL MATCH lines) before its last RETURN and
 * ``extraReturn`` (", var, ...") added to that RETURN's projection. The result's own ORDER BY,
 * SKIP and LIMIT stay where Cypher puts them, after the projection: the expansion widens the
 * pattern, never the paging the query asked for. A query with no RETURN returns ``projection``.
 */
export function withExpansion(
  query: string,
  matchBlock: string,
  extraReturn: string,
  projection: string,
): string {
  const last = lastReturn(query);
  const added = matchBlock && `\n${matchBlock}`;
  if (last === null) return `${query.trim()}${added}\nRETURN ${projection}`;
  const { before, own, paging } = last;
  return `${before.trim()}${added}\nRETURN ${own}${extraReturn}${paging && `\n${paging}`}`;
}

/** Each label ``query`` declares, as written (a compound label whole), to every variable bound to
 * it, in the order written. Read from the query, not the result: an OPTIONAL MATCH branch that
 * returned no rows still declares its label and must remain matchable. */
function variablesByLabel(query: string): Map<string, string[]> {
  const held = new Map<string, string[]>();
  for (const m of patternsOf(query).matchAll(/\(\s*(\w+)\s*:([\w:]+)\s*(?:\{[^}]*\}\s*)?\)/g)) {
    const [, variable, label] = m;
    const vars = held.get(label) ?? [];
    if (!vars.includes(variable)) vars.push(variable);
    held.set(label, vars);
  }
  return held;
}

/** ``written`` (each label as the query writes it, to its variables) by the one label the server
 * reads each as (``labelsRead``); and those it reads as several, which no path starts from: the
 * path's own pattern would keep the rows of one of them alone. */
function variablesRead(
  written: ReadonlyMap<string, string[]>,
  scope: PathScope,
): { vars: Map<string, string[]>; several: string[] } {
  const vars = new Map<string, string[]>();
  const several: string[] = [];
  for (const [label, variables] of written) {
    const read = labelsRead(label, scope.nodeLabels);
    if (read.length > 1) several.push(label);
    else vars.set(read[0], [...(vars.get(read[0]) ?? []), ...variables]);
  }
  return { vars, several };
}

/** The refusal of a drop or a drag onto a virtual node, which the query made (REQ-2168): the model
 * has no relationship of it, whatever label it was given. */
const VIRTUAL: DropRefused = { refused: { key: "graphFrame.cypherVirtualNoRel" } };

/** Why nothing joins a result that draws ``nodes``, where every one of them is virtual. */
export function virtualResult(nodes: Iterable<GNode>): DropRefused | null {
  const drawn = [...nodes];
  return drawn.length > 0 && drawn.every((n) => n.virtual) ? VIRTUAL : null;
}

/**
 * ``query`` joined to ``compoundLabel``, the label dropped (or, with ``targets``, the name of what
 * was dropped: a domain label, joined at the nearest of its tables' labels, ``targets``, each named:
 * REQ-2376, a drop writes no node of a label and no hop of a type it does not name).
 */
export function buildDropExpansion(
  query: string,
  compoundLabel: string,
  schemaRels: SchemaRel[],
  parameterized: ReadonlySet<string>,
  scope: PathScope,
  targets: readonly string[] = [compoundLabel],
): DropExpansion | DropRefused {
  // The relationship types are the server's, from the acting role's label map
  // (/data/graph-schema, the sidebar's Relationship Types): only a type it registers is written, so
  // the translator never meets a type it does not know (REQ-1586).
  const reachable = targets.filter((l) => !parameterized.has(l));
  if (reachable.length === 0)
    return {
      refused: { key: "graphFrame.sparqlDropParameterized", values: { name: compoundLabel } },
    };
  const labelled = labelledBranches(query, schemaRels, parameterized, scope);
  if ("refused" in labelled) return labelled;
  const { branches } = labelled;

  // Each branch's paths from the labels it holds, each anchored on the first variable of its start.
  const routes = branches.map((branch) => {
    const written = variablesByLabel(branch);
    const { vars, several } = variablesRead(written, scope);
    const found = dropPath(schemaRels, [...vars.keys()], reachable, parameterized, scope);
    return { written, vars, several, found };
  });
  const held = [...new Set(routes.flatMap((r) => [...r.written.keys()]))];
  if (held.length === 0) return { refused: { key: "graphFrame.cypherDropNoLabel" } };
  const starts = routes.map(({ vars, found }) =>
    "starts" in found
      ? found.starts.map(({ start, paths }) => ({
          anchor: (vars.get(start) as string[])[0],
          paths,
        }))
      : [],
  );
  if (starts.every((s) => s.length === 0)) {
    const several = routes.flatMap((r) => r.several);
    if (several.length > 0)
      return { refused: { key: "graphFrame.cypherDropManyDomains", values: { name: several[0] } } };
    const hops = routes
      .map(({ found }) => ("hops" in found ? found.hops : null))
      .filter((h): h is number => h !== null);
    return noPath(compoundLabel, held, hops.length > 0 ? Math.min(...hops) : null);
  }
  return writtenParts(query, labelled, starts, (label) => label);
}

/**
 * ``query`` with the relationships of ``type``, the relationship pill dropped, of the nodes it
 * holds (REQ-2135): each variable of a label the type joins is a UNION ALL part of its own, for
 * each label at the other end, all in the one pair of columns named for the type. Never read apart
 * from the result, ``(x)-[:T]-(y)``: that would set every relationship of the type beside each row.
 * A far end is of the selected domains and takes no arguments to read, as a path's is.
 */
export function buildRelationshipDrop(
  query: string,
  type: string,
  schemaRels: SchemaRel[],
  parameterized: ReadonlySet<string>,
  scope: PathScope,
): DropExpansion | DropRefused {
  const rels = schemaRels.filter((r) => r.type === type);
  const labelled = labelledBranches(query, schemaRels, parameterized, scope);
  if ("refused" in labelled) return labelled;

  /** The type's hops from ``label``, one for each label it reaches. */
  const hopsFrom = (label: string): SchemaStep<SchemaRel>[] => {
    const hops = rels.flatMap((edge) => [
      ...(edge.source === label ? [{ edge, from: label, to: edge.target }] : []),
      ...(edge.target === label && edge.source !== label
        ? [{ edge, from: label, to: edge.source }]
        : []),
    ]);
    return [...new Map(hops.map((h) => [h.to, h])).values()];
  };
  const routes = labelled.branches.map((branch) => {
    const written = variablesByLabel(branch);
    const { vars, several } = variablesRead(written, scope);
    const hops = [...vars].flatMap(([label, variables]) =>
      hopsFrom(label).flatMap((hop) => variables.map((anchor) => ({ anchor, hop }))),
    );
    return { written, several, hops };
  });
  const held = [...new Set(routes.flatMap((r) => [...r.written.keys()]))];
  if (held.length === 0) return { refused: { key: "graphFrame.cypherDropNoLabel" } };
  const hops = routes.flatMap((r) => r.hops);
  if (hops.length === 0) {
    const several = routes.flatMap((r) => r.several);
    return {
      refused:
        several.length > 0
          ? { key: "graphFrame.cypherDropManyDomains", values: { name: several[0] } }
          : { key: "graphFrame.sparqlDropNoEnd", values: { name: type } },
    };
  }
  if (hops.every(({ hop }) => parameterized.has(hop.to)))
    return {
      refused: { key: "graphFrame.sparqlDropEdgeParameterized", values: { name: type } },
    };
  const through = pathThrough(
    scope,
    rels.flatMap((r) => [r.source, r.target]),
  );
  const starts = routes.map((r) =>
    r.hops
      .filter(({ hop }) => through.has(hop.to) && !parameterized.has(hop.to))
      .map(({ anchor, hop }) => ({ anchor, paths: [[hop]] })),
  );
  if (starts.every((s) => s.length === 0)) return noPath(type, held, null);
  return writtenParts(query, labelled, starts, () => type);
}

/** A query's UNION branches, the words between them, and what labelling its nodes says. */
interface Labelled {
  branches: string[];
  joins: string[];
  notices: DropNotice[];
}

/** ``query``'s branches; one whose nodes have no label is first given them from the schema. */
function labelledBranches(
  query: string,
  schemaRels: SchemaRel[],
  parameterized: ReadonlySet<string>,
  scope: PathScope,
): Labelled | DropRefused {
  const { branches, joins } = branchesOf(query);
  const labelled =
    branches.length === 1 ? labelEndpoints(branches[0], schemaRels, parameterized, scope) : null;
  if (labelled === null) return { branches, joins, notices: [] };
  if ("refused" in labelled) return labelled;
  return {
    branches: labelled.branches,
    joins: labelled.branches.slice(1).map(() => "UNION ALL"),
    notices: [...labelled.notices],
  };
}

/** The paths a drop adds from one variable. */
interface DropStart {
  anchor: string;
  paths: SchemaStep<SchemaRel>[][];
}

/** ``query`` with what each of its branches adds, ``starts`` (none: its columns are nulls).
 * ``columnOf`` names a step's columns, by the label it reaches. */
function writtenParts(
  query: string,
  { branches, joins, notices }: Labelled,
  starts: DropStart[][],
  columnOf: (label: string) => string,
): DropExpansion {
  // A part per start of each branch, joined as the query joins its own branches (Cypher takes no
  // UNION beside UNION ALL). A branch that may write is never repeated: it takes its first start.
  const between = joins[0] ?? "UNION ALL";
  const parts = branches.flatMap((branch, b): DropPart[] => {
    if (starts[b].length === 0) return [{ branch, join: joins[b - 1], from: null }];
    const added = mayWrite(branch) ? starts[b].slice(0, 1) : starts[b];
    return added.map((from, s) => ({ branch, join: s === 0 ? joins[b - 1] : between, from }));
  });

  // One free (rel, target) variable pair per step of each path, the same names in every part so
  // the parts return the same columns: a slot is a path's step counted from its end (the dropped
  // label is the same column in every part), named on the first part that has it. Each path gets
  // its own OPTIONAL MATCH: a single-hop pattern resolves one relationship mapping, so alternation
  // is not a spelling the translator accepts.
  const trimmed = query.trim();
  const taken = (v: string) =>
    branches.some((b) => b.includes(`[${v}`) || b.includes(` ${v}`) || b.includes(`(${v}`)) ||
    trimmed.includes(`(${v}`);
  const nameOf = (label: string) =>
    (label.split(":").pop() ?? label).replace(/[^a-zA-Z0-9]/g, "").slice(0, 12);
  const slots = new Map<string, { relVar: string; targetVar: string }>();
  const counters = new Map<string, number>();
  const slotOf = (path: number, fromEnd: number, label: string) => {
    const key = `${path}.${fromEnd}`;
    const known = slots.get(key);
    if (known) return known;
    const suffix = nameOf(columnOf(label));
    let counter = counters.get(suffix) ?? 1;
    let relVar = `r${suffix}`;
    let targetVar = `m${suffix}`;
    const named = [...slots.values()];
    while (
      taken(relVar) ||
      taken(targetVar) ||
      named.some((p) => p.relVar === relVar || p.targetVar === targetVar)
    ) {
      counter++;
      relVar = `r${suffix}${counter}`;
      targetVar = `m${suffix}${counter}`;
    }
    counters.set(suffix, counter);
    const slot = { relVar, targetVar };
    slots.set(key, slot);
    return slot;
  };
  const written = parts.map(({ from }) => {
    if (from === null) return null;
    const { anchor, paths } = from;
    const lines = paths.map((steps: SchemaStep<SchemaRel>[], p) => {
      const chain = steps
        .map((s, i) => {
          const { relVar, targetVar } = slotOf(p, i - steps.length, s.to);
          // A relationship of a label to itself is walked along its direction: undirected, an
          // OPTIONAL hop reaches it both ways, two mappings, which the translator refuses.
          const arrow = s.edge.source === s.edge.target ? "->" : "-";
          return `-[${relVar}:${s.edge.type}]${arrow}(${targetVar}:${s.to})`;
        })
        .join("");
      return `OPTIONAL MATCH (${anchor})${chain}`;
    });
    const keys = new Set(
      paths.flatMap((steps, p) => steps.map((_, i) => `${p}.${i - steps.length}`)),
    );
    return { anchor, keys, lines };
  });
  const order = [...slots.entries()];
  const rewritten = parts.map(({ branch }, i) => {
    const w = written[i];
    const extra = order
      .map(([key, { relVar, targetVar }]) =>
        w?.keys.has(key)
          ? `, ${relVar}, ${targetVar}`
          : `, null AS ${relVar}, null AS ${targetVar}`,
      )
      .join("");
    const lines = w?.lines.join("\n") ?? "";
    const projection = `${w?.anchor ?? ""}${extra}`.replace(/^, /, "");
    return withExpansion(branch, lines, extra, projection);
  });
  const lastSteps = new Set(starts.flat().flatMap(({ paths }) => paths.map((_, p) => `${p}.-1`)));
  return {
    query: rewritten.reduce((q, branch, i) => `${q}\n${parts[i].join}\n${branch}`),
    targetVars: order.filter(([key]) => lastSteps.has(key)).map(([, s]) => s.targetVar),
    notices,
  };
}

/** The most rows the paths between two dropped nodes are read to. */
const NODE_PATH_ROWS = 25;

/**
 * The query a node dragged onto another runs (REQ-2135): every shortest path of the data between the
 * two, within MAX_SCHEMA_HOPS. Its pattern names the relationship types it may take: each one whose
 * every relationship joins labels a path may pass through (``pathThrough``) or the two ends, and
 * none from a constant, so the walk stays in the selected domains and out of a system domain
 * neither node is of. Refused for a virtual node, and by name
 * where a node's key is not known (``key`` is a label's key column), and where no such path joins
 * the two labels.
 */
export function nodePathQuery(
  from: GNode,
  to: GNode,
  key: (label: string) => string | undefined,
  schemaRels: readonly SchemaRel[],
  parameterized: ReadonlySet<string>,
  scope: PathScope,
): { query: string } | DropRefused {
  if (from.virtual || to.virtual) return VIRTUAL;
  const keyed = ([variable, node]: [string, GNode]) => {
    const column = key(node.label);
    const value = column === undefined ? undefined : node.properties[column];
    if (value === undefined || value === null) return null;
    const literal =
      typeof value === "number"
        ? value
        : `'${String(value).replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
    return `${variable}.${column} = ${literal}`;
  };
  const a = keyed(["a", from]);
  const b = keyed(["b", to]);
  if (a === null || b === null)
    return {
      refused: { key: "graphFrame.cypherPathNoKey", values: { from: from.label, to: to.label } },
    };
  const ends = [from.label, to.label];
  const through = pathThrough(scope, ends);
  const joins = (label: string) => through.has(label) || ends.includes(label);
  // A type is taken whole or not at all: a variable-length pattern names types, not the labels
  // between, so a type with one relationship outside the scope is left out. So is a link from a
  // constant (HAS_TABLE): the server leaves it out of a walk that does not name it, and a walk that
  // names it joins on no column of the table, which the engine refuses.
  const outside = new Set(
    schemaRels
      .filter((r) => r.constantSource || !joins(r.source) || !joins(r.target))
      .map((r) => r.type),
  );
  const taken = schemaRels.filter((r) => !outside.has(r.type));
  const { paths, hops } = shortestSchemaPaths(
    taken,
    [from.label],
    [to.label],
    parameterized,
    through,
  );
  if (paths.length === 0) return noPath(to.label, [from.label], hops);
  const types = [...new Set(taken.map((r) => r.type))].sort().join("|");
  return {
    query: [
      `MATCH p = allShortestPaths((a:${from.label})-[:${types}*..${MAX_SCHEMA_HOPS}]-(b:${to.label}))`,
      `WHERE ${a} AND ${b}`,
      "RETURN p",
      `LIMIT ${NODE_PATH_ROWS}`,
    ].join("\n"),
  };
}

const NUMERIC_TYPES = new Set([
  "integer",
  "bigint",
  "int",
  "int4",
  "int8",
  "smallint",
  "float",
  "double precision",
  "numeric",
  "decimal",
  "real",
  "float4",
  "float8",
]);

/** The WHERE clauses binding a parameterized node's native filter columns, for those given a value. */
export function nativeFilterClauses(
  varName: string,
  filterColumns: { name: string; type: string }[],
  params: Record<string, string>,
): string[] {
  return filterColumns
    .filter((col) => params[col.name] !== "")
    .map(({ name, type }) => {
      const v = params[name];
      const lit = NUMERIC_TYPES.has((type ?? "").toLowerCase())
        ? v
        : `'${v.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
      return `${varName}._nf_${name} = ${lit}`;
    });
}
