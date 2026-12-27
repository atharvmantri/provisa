// Copyright (c) 2026 Kenneth Stott
// Canary: 2b7f40c9-58e1-4d3a-a6f2-c90e1d4b7a35
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2465: an answer of the conversation is put on the agent's page as a data widget that reads
// the query it came from; an answer whose query is not shown offers nothing.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ResultsVersion } from "../../../hooks/useMcpChat";
import { fireEvent, render, screen, waitFor } from "../../../test-utils/render";
import { AddToPage } from "../AddToPage";

const rowsOf = (statement: string | null) => ({
  type: "rows" as const,
  columns: ["region", "profit"],
  value: [{ region: "east", profit: 3 }],
  made_by: {
    call: "c1",
    tool: "run_sql",
    statement,
    command: null,
    total_rows: 1,
    truncated: false,
  },
});
const version = (statement: string | null): ResultsVersion =>
  ({
    shows: "Profit",
    changed: "New",
    at: "2026-12-26T09:00:00Z",
    results: { profit: rowsOf(statement), summary: { type: "text", value: "Up." } },
    now: {},
  }) as unknown as ResultsVersion;

let sent: { url: string; body: unknown }[];
beforeEach(() => {
  sent = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    sent.push({ url: String(url), body: JSON.parse(init!.body as string) });
    return new Response(JSON.stringify({ name: "profitability" }), { status: 200 });
  });
});
afterEach(() => vi.restoreAllMocks());

describe("adding an answer to the page", () => {
  it("adds the query the answer came from as the widget asked for", async () => {
    const added = vi.fn();
    render(<AddToPage agent="profitability" version={version("SELECT 1")} onAdded={added} />);
    fireEvent.click(screen.getByTestId("agent-add-profit-chart"));
    await waitFor(() => expect(added).toHaveBeenCalled());
    expect(sent).toHaveLength(1);
    expect(sent[0].url).toMatch(/\/agent-definitions\/profitability\/pin$/);
    expect(sent[0].body).toEqual({ widget: "chart", sql: "SELECT 1" });
    expect(screen.getByRole("status")).toHaveTextContent("Added to the page.");
  });

  it("offers nothing for an answer whose query is not shown", () => {
    render(<AddToPage agent="profitability" version={version(null)} onAdded={() => {}} />);
    expect(screen.queryByTestId("agent-add-to-page")).toBeNull();
  });
});
