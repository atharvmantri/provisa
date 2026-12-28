// Copyright (c) 2026 Kenneth Stott
// Canary: 67ed703f-38ee-45ae-9430-3cdcc93aecb1
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-1430 (amended 2026-12-26, A PROVISA SPINNER): the theme registers the Provisa loader as
// Mantine's Loader type, so every Loader, the page loader and a loading button draw the Provisa
// mark in the theme colour, and reduced motion makes it pulse instead of spin.

import { Button, Loader, MantineProvider } from "@mantine/core";
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { theme } from "../../theme/theme";
import { PageLoading } from "../PageLoading";

const prefersReduced = (reduce: boolean) =>
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query: string) =>
      ({
        matches: reduce && query.includes("prefers-reduced-motion: reduce"),
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      }) as MediaQueryList,
  );

const inTheme = (ui: React.ReactNode) =>
  render(<MantineProvider theme={theme}>{ui}</MantineProvider>);

describe("the Provisa loader", () => {
  afterEach(() => vi.restoreAllMocks());

  it("is the theme's Loader: a plain <Loader /> draws the Provisa mark, spinning", () => {
    prefersReduced(false);
    inTheme(<Loader data-testid="l" />);
    const root = screen.getByTestId("l");
    expect(root).toHaveAttribute("data-provisa-loader");
    expect(root).toHaveAttribute("data-motion", "spin");
    const svg = root.querySelector("svg")!;
    expect(svg).toHaveAttribute("aria-hidden", "true");
    expect(svg.querySelector(".pl-stem")).not.toBeNull();
    expect(svg.querySelector(".pl-arc")).not.toBeNull();
    expect(svg.querySelector(".pl-dot")).not.toBeNull();
  });

  it("keeps Mantine's root class so size and colour come from --loader-size and --loader-color", () => {
    prefersReduced(false);
    inTheme(<Loader size="xs" color="red" data-testid="l" />);
    const root = screen.getByTestId("l");
    expect(root.className).toContain(Loader.classes.root);
    expect(root.style.getPropertyValue("--loader-size")).not.toBe("");
    expect(root.style.getPropertyValue("--loader-color")).not.toBe("");
  });

  it("pulses instead of spinning when motion is reduced", async () => {
    prefersReduced(true);
    inTheme(<Loader data-testid="l" />);
    await waitFor(() => expect(screen.getByTestId("l")).toHaveAttribute("data-motion", "pulse"));
  });

  it("is what the page loader and a loading button show", () => {
    prefersReduced(false);
    const { container } = inTheme(
      <>
        <PageLoading message="Loading sources" />
        <Button loading>Save</Button>
      </>,
    );
    expect(
      screen.getByTestId("page-loading").querySelector("[data-provisa-loader]"),
    ).not.toBeNull();
    expect(container.querySelector("button [data-provisa-loader]")).not.toBeNull();
  });
});
