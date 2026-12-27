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
import { expectFilterFindsEveryCell } from "../../../test-utils/listFilter";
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

const pick = async (n: number) =>
  userEvent.click(within(await screen.findByTestId(`found-names-item-${n}`)).getByRole("checkbox"));

beforeEach(() => {
  vi.clearAllMocks();
  api.fetchFoundNames.mockResolvedValue(FOUND);
  api.decideFoundNames.mockResolvedValue({ decided: 1 });
});

const onSettings = vi.fn();

describe("FoundNamesReview", () => {
  it("narrows by status and by name, counting each, and selects only what is shown", async () => {
    render(<FoundNamesReview onSettings={onSettings} />);
    await pick(0);
    expect(screen.getByTestId("found-names-counts")).toHaveTextContent("Waiting");
    await userEvent.click(within(screen.getByTestId("found-names-counts")).getByText(/^Waiting/));
    expect(screen.getByTestId("found-names-item-2")).toBeInTheDocument();
    expect(screen.queryByTestId("found-names-item-0")).toBeNull();
    expect(screen.queryByTestId("found-names-bulk")).toBeNull();
    await userEvent.type(screen.getByPlaceholderText("Filter names"), "zzz");
    await userEvent.click(await screen.findByTestId("found-names-empty-action"));
    expect(await screen.findByTestId("found-names-item-0")).toBeInTheDocument();
  });

  it("finds each name by every text its row shows", async () => {
    render(<FoundNamesReview onSettings={onSettings} />);
    await screen.findByTestId("found-names-item-0");
    await expectFilterFindsEveryCell(screen.getByTestId("found-names-filter"), () =>
      screen.getByTestId("found-names-table"),
    );
  });

  it("offers the scan settings while no name is found", async () => {
    api.fetchFoundNames.mockResolvedValue({ ...FOUND, values: [] });
    render(<FoundNamesReview onSettings={onSettings} />);
    await userEvent.click(await screen.findByTestId("found-names-empty-action"));
    expect(onSettings).toHaveBeenCalled();
  });

  it("lists every found name with its status, those waiting first", async () => {
    render(<FoundNamesReview onSettings={onSettings} />);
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
    render(<FoundNamesReview onSettings={onSettings} />);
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
    render(<FoundNamesReview onSettings={onSettings} />);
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
    render(<FoundNamesReview onSettings={onSettings} />);
    await pick(2);
    await userEvent.click(screen.getByTestId("found-names-approve"));
    expect(await screen.findByTestId("found-names-problem")).toHaveTextContent("No found value");
    expect(screen.getByTestId("found-names-bulk")).toBeInTheDocument();
  });

  it("counts the names by state above the list, and a state chosen narrows it (REQ-2277 rule 12)", async () => {
    render(<FoundNamesReview onSettings={onSettings} />);
    const counts = await screen.findByTestId("found-names-counts");
    expect(within(counts).getByTestId("found-names-counts-total")).toHaveTextContent("3");
    expect(within(counts).getByTestId("found-names-counts-waiting")).toHaveTextContent("1");
    await userEvent.click(within(counts).getByText("Rejected"));
    await waitFor(() =>
      expect(screen.getAllByTestId(/^found-names-state-/).map((c) => c.textContent)).toEqual([
        "Rejected",
      ]),
    );
  });

  it("the filter box narrows the list to the names it matches", async () => {
    render(<FoundNamesReview onSettings={onSettings} />);
    await userEvent.type(await screen.findByTestId("found-names-filter"), "lovelace");
    await waitFor(() => expect(screen.queryByTestId("found-names-item-0")).toBeNull());
    expect(screen.getByTestId("found-names-item-2")).toHaveTextContent("Ada Lovelace");
  });

  it("tells a reader who is no steward that stewards decide", async () => {
    api.fetchFoundNames.mockResolvedValue({ can_decide: false, hidden_count: 3, values: [] });
    render(<FoundNamesReview onSettings={onSettings} />);
    expect(await screen.findByTestId("found-names-readonly")).toBeInTheDocument();
    expect(screen.queryByTestId("found-names-table")).toBeNull();
  });
});
