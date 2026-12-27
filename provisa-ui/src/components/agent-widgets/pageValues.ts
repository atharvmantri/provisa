// Copyright (c) 2026 Kenneth Stott
// Canary: 8d41e6b2-0a7f-4c39-91d5-e2b6f3a8c057
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2465 (A FILTER IS A PAGE VALUE): the values a page's filters set, as the server reads them
// (provisa/agents/contract.py, page_values; provisa/agents/widgets.py, opening_values).

import type {
  AgentBlock,
  AgentValue,
  AgentWidget,
  WidgetParameter,
  WidgetRows,
  WidgetSource,
} from "../../api/agents";

export type PageValues = Record<string, AgentValue>;

export interface PageFilter {
  name: string;
  label: string;
  type: "text" | "number" | "date" | "choice";
  options: string[];
  default: AgentValue;
}

/** The filters of a page as the server writes them: every parameter of the widget is there. */
export function filtersOf(layout: AgentBlock[]): PageFilter[] {
  return layout
    .filter((b) => b.widget === "filter")
    .map((b) => b.parameters as unknown as PageFilter);
}

/** The page values a page opens with: each filter's default, null for one with none. */
export function openingValues(layout: AgentBlock[]): PageValues {
  return Object.fromEntries(filtersOf(layout).map((f) => [f.name, f.default]));
}

export function sameValues(a: PageValues, b: PageValues): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** The source a block draws; null for one that draws a result of the contract. */
export function sourceOf(block: AgentBlock): WidgetSource | null {
  return (block.parameters.source as WidgetSource | null | undefined) ?? null;
}

/** Whether a block draws rows of a source of its own, which it reads itself when the page opens. */
export const readsOwnRows = (block: AgentBlock): boolean => {
  const source = sourceOf(block);
  return source !== null && source.kind !== "entity";
};

/** The types of parameter the data widgets brought (REQ-2465), which their own fields draw. */
export const DATA_PARAMETERS: ReadonlySet<WidgetParameter["type"]> = new Set([
  "source",
  "filters",
  "list",
  "typed",
  "value",
]);

/** `block` with its parameter `name` set to `value`. A data widget draws a result or a source of
 *  its own: choosing one leaves the other. */
export function withParameter(
  block: AgentBlock,
  widget: AgentWidget,
  name: string,
  value: unknown,
): AgentBlock {
  const others = widget.drawn_from.filter((n) => n !== name && value !== null);
  const kept = Object.entries(block.parameters).filter(([n]) => !others.includes(n));
  return { ...block, parameters: { ...Object.fromEntries(kept), [name]: value } };
}

/** What a page that is only shown (the live view beside the agent's form) gives its data widgets:
 *  its opening values, and no read, so that each says what it reads and reads nothing. */
export function shownOnly(layout: AgentBlock[]): {
  values: PageValues;
  onValue: (name: string, value: AgentValue) => void;
  readRows: ((at: number, values: PageValues) => Promise<WidgetRows>) | null;
} {
  return { values: openingValues(layout), onValue: () => {}, readRows: null };
}
