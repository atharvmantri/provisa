// Copyright (c) 2026 Kenneth Stott
// Canary: 5e8ad5f9-b9f4-4fbe-90f7-498ceac99cdf
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2282: the Entities page's Found names tab lists the names found in scanned text, those waiting
// for review first; a steward approves or rejects the rows selected.

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "../../../test-utils/render";
import userEvent from "@testing-library/user-event";
import type { FoundName, FoundNames } from "../../../api/entityText";

const api = vi.hoisted(() => ({ fetchFoundNames: vi.fn(), decideFoundNames: vi.fn() }));
vi.mock("../../../api/entityText", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../../api/entityText")>()),
  ...api,
}));
const toast = vi.hoisted(() => ({ notifySuccess: vi.fn() }));
vi.mock("../../../lib/notifySuccess", () => toast);

import { FoundNamesReview } from "../FoundNamesReview";

const name = (display_value: string, entity: string, more: Partial<FoundName>): FoundName => ({
  entity,
  norm_value: display_value.toLowerCase(),
  display_value,
  confidence: 0.85,
  mentions: 3,
  examples: [display_value],
  approved: false,
  rejected: false,
  ...more,
});

const FOUND: FoundNames = {
  can_decide: true,
  hidden_count: 2,
  values: [
    name("Cat 2", "text_organization", { approved: true }),
    name("Data Act", "text_law", { rejected: true }),
    name("Ada Lovelace", "text_person", { examples: ["Ada Lovelace", "ada lovelace"] }),
  ],
};

const openSettings = vi.fn();

const pick = async (n: number) =>
  userEvent.click(within(await screen.findByTestId(`found-names-item-${n}`)).getByRole("checkbox"));

beforeEach(() => {
  vi.clearAllMocks();
  api.fetchFoundNames.mockResolvedValue(FOUND);
  api.decideFoundNames.mockResolvedValue({ decided: 1 });
});

describe("FoundNamesReview", () => {
  it("lists every found name with its status, those waiting first", async () => {
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    const waiting = await screen.findByTestId("found-names-item-2");
    expect(waiting).toHaveTextContent("Ada Lovelace");
    expect(waiting).toHaveTextContent("Person (from text)");
    expect(waiting).toHaveTextContent("85%");
    expect(screen.getAllByTestId(/^found-names-state-/).map((cell) => cell.textContent)).toEqual([
      "Waiting",
      "Added",
      "Rejected",
    ]);
    expect(screen.getByTestId("found-names-hidden")).toHaveTextContent("2");
    expect(screen.queryByTestId("found-names-bulk")).toBeNull();
  });

  it("approves the names selected and reads the list again", async () => {
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    await pick(2);
    await userEvent.click(screen.getByTestId("found-names-approve"));
    await waitFor(() =>
      expect(api.decideFoundNames).toHaveBeenCalledWith(
        [{ entity: "text_person", norm_value: "ada lovelace" }],
        true,
      ),
    );
    await waitFor(() => expect(api.fetchFoundNames).toHaveBeenCalledTimes(2));
    expect(toast.notifySuccess).toHaveBeenCalledWith("Names approved: 1.");
  });

  it("rejects a name the scan added at once", async () => {
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    await pick(0);
    await userEvent.click(screen.getByTestId("found-names-reject"));
    await waitFor(() =>
      expect(api.decideFoundNames).toHaveBeenCalledWith(
        [{ entity: "text_organization", norm_value: "cat 2" }],
        false,
      ),
    );
  });

  it("shows why a decision was refused and keeps the selection", async () => {
    api.decideFoundNames.mockRejectedValue(new Error("No found value"));
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    await pick(2);
    await userEvent.click(screen.getByTestId("found-names-approve"));
    expect(await screen.findByTestId("found-names-problem")).toHaveTextContent("No found value");
    expect(screen.getByTestId("found-names-bulk")).toBeInTheDocument();
  });

  it("counts the names by status beside the filter, and a status chip narrows the list", async () => {
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    const line = await screen.findByTestId("filter-line");
    expect(within(line).getByTestId("found-names-filter")).toBeInTheDocument();
    expect(within(line).getByTestId("found-names-counts-total")).toHaveTextContent("3");
    expect(within(line).getByTestId("found-names-counts-waiting")).toHaveTextContent("1");
    await userEvent.click(
      within(line).getByTestId("found-names-counts-waiting").querySelector("input")!,
    );
    await waitFor(() =>
      expect(screen.getAllByTestId(/^found-names-state-/).map((cell) => cell.textContent)).toEqual([
        "Waiting",
      ]),
    );
  });

  it("a filter that matches nothing offers to clear it", async () => {
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    await userEvent.type(await screen.findByTestId("found-names-filter"), "zzz");
    const empty = await screen.findByTestId("found-names-empty");
    expect(empty).toHaveTextContent("No found names match the filter.");
    await userEvent.click(within(empty).getByRole("button"));
    expect(await screen.findByTestId("found-names-item-2")).toBeInTheDocument();
  });

  it("with no name found, leads to the Settings tab where text is scanned", async () => {
    api.fetchFoundNames.mockResolvedValue({ can_decide: true, hidden_count: 0, values: [] });
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    const empty = await screen.findByTestId("found-names-empty");
    await userEvent.click(within(empty).getByRole("button", { name: "Open Settings" }));
    expect(openSettings).toHaveBeenCalledTimes(1);
  });

  it("tells a reader who is no steward that stewards decide", async () => {
    api.fetchFoundNames.mockResolvedValue({ can_decide: false, hidden_count: 3, values: [] });
    render(<FoundNamesReview onOpenSettings={openSettings} />);
    expect(await screen.findByTestId("found-names-readonly")).toBeInTheDocument();
    expect(screen.queryByTestId("found-names-table")).toBeNull();
  });
});
