// Copyright (c) 2026 Kenneth Stott
// Canary: 07d9279d-0ea2-4c67-a975-7ece9c6954c2
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2427: an answer's table sorts and groups as the SQL results grid does and has its copy and
// download commands. It has no filters: narrowing an answer is a follow-up question.

import { expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { render, screen, within } from "../../../test-utils/render";
import { ResultTable } from "../ResultTable";

const STOCK = {
  columns: ["name", "species", "price"],
  rows: [
    { name: "Rex", species: "dog", price: "80.00" },
    { name: "Tom", species: "cat", price: "120.50" },
    { name: "Ace", species: "dog", price: "9.00" },
  ],
};
const names = () =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((r) => r.firstElementChild!.textContent);
const press = (testId: string) => userEvent.click(screen.getByTestId(testId));

it("sorts by a column, a decimal by its value: up, down, then as it came", async () => {
  render(<ResultTable result={STOCK} />);
  const header = () => screen.getByRole("columnheader", { name: /price/i });
  await press("results-sort-price");
  expect(names()).toEqual(["Ace", "Rex", "Tom"]);
  expect(header()).toHaveAttribute("aria-sort", "ascending");
  await press("results-sort-price");
  expect(names()).toEqual(["Tom", "Rex", "Ace"]);
  await press("results-sort-price");
  expect(names()).toEqual(["Rex", "Tom", "Ace"]);
  expect(header()).not.toHaveAttribute("aria-sort");
});

it("groups by a column under headers that fold, and has no filters", async () => {
  render(<ResultTable result={STOCK} />);
  await press("results-group-species");
  expect(names()).toEqual(["species:dog(2)", "Rex", "Ace", "species:cat(1)", "Tom"]);
  await press("group-row-species-dog");
  expect(names()).toEqual(["species:dog(2)", "species:cat(1)", "Tom"]);
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
});

it("copies its rows as they are ordered, from a strip shown on hover", async () => {
  const user = userEvent.setup();
  const wrote = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue();
  render(<ResultTable result={STOCK} />);
  const bar = screen.getByRole("toolbar", { name: "Results commands" });
  expect(bar).toHaveClass("hover-bar");
  expect(bar.parentElement).toHaveClass("hover-bar-host");
  await user.click(screen.getByTestId("results-sort-name"));
  await user.click(within(bar).getByRole("button", { name: "Copy" }));
  expect(wrote).toHaveBeenCalledWith(
    "name\tspecies\tprice\nAce\tdog\t9.00\nRex\tdog\t80.00\nTom\tcat\t120.50",
  );
  expect(within(bar).getByRole("button", { name: "Download CSV" })).toBeEnabled();
  expect(within(bar).getByRole("button", { name: "Download XLSX" })).toBeEnabled();
});

it("sorts every row of a long answer, and pages them", async () => {
  const rows = Array.from({ length: 120 }, (_, rank) => ({ name: `pet ${rank}`, rank }));
  render(<ResultTable result={{ columns: ["name", "rank"], rows }} />);
  await press("results-sort-rank");
  await press("results-sort-rank");
  expect(names()).toHaveLength(50);
  expect(names()[0]).toBe("pet 119");
  await userEvent.click(screen.getByRole("button", { name: "3" }));
  expect(names().at(-1)).toBe("pet 0");
});
