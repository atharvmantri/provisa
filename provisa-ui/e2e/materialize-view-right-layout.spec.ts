// Copyright (c) 2026 Kenneth Stott
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2516, drawn at 1280 and 1900 wide: the Roles page offers materialize_view and says what a
// holder may do with it, and a materialized view's form says before the save that it becomes a
// request. Who may materialize is the server's answer (tests/unit/test_materialize_view_right.py);
// here it is given as "becomes a request", so what the form shows for it is what is drawn.

import { test, expect, BACKEND_URL, type Page } from "./coverage";
import { clickHeadAction, openListRowDetail, openTablesPage } from "./source-to-query-helpers";

test.describe.configure({ timeout: 240_000 });

const ROLE = "mv_right_layout";

test.beforeEach(async ({ request }) => {
  const made = await request.post(`${BACKEND_URL}/admin/graphql`, {
    data: {
      query: "mutation Make($input: RoleInput!) { createRole(input: $input) { success message } }",
      variables: {
        input: {
          id: ROLE,
          description: "Authors views and materializes them",
          capabilities: ["create_view", "materialize_view"],
          domainAccess: ["*"],
          parents: ["org_admin"],
        },
      },
    },
  });
  const { data } = (await made.json()) as {
    data: { createRole: { success: boolean; message: string } };
  };
  expect(data.createRole.success, data.createRole.message).toBe(true);
});

test.afterEach(async ({ request }) => {
  await request.post(`${BACKEND_URL}/admin/graphql`, {
    data: {
      query: "mutation Drop($id: String!) { deleteRole(id: $id) { success } }",
      variables: { id: ROLE },
    },
  });
});

async function noWiderThanTheWindow(page: Page): Promise<void> {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow, "page wider than the window").toBeLessThanOrEqual(0);
}

for (const width of [1280, 1900]) {
  test(`the right to materialize views is offered and asked for at ${width}px`, async ({
    page,
  }, info) => {
    const shot = async (name: string) => {
      await info.attach(`${name}-${width}.png`, {
        body: await page.screenshot(),
        contentType: "image/png",
      });
      await noWiderThanTheWindow(page);
    };
    await page.addInitScript(() => localStorage.setItem("provisa_tour_seen", "true"));
    await page.setViewportSize({ width, height: 1000 });

    await page.goto("/security/roles");
    await page.getByTestId(`role-description-${ROLE}`).click({ timeout: 60_000 });
    await page.getByTestId(`edit-role-${ROLE}`).click();
    await page.getByRole("textbox", { name: "Capabilities" }).click();
    const tick = page.getByTestId("capability-tick-materialize_view");
    await tick.scrollIntoViewIfNeeded();
    await tick.hover();
    await expect(page.getByRole("tooltip")).toContainText("release data from the rules");
    await shot("roles");

    await page.route("**/admin/graphql", async (route) => {
      const body = route.request().postData() ?? "";
      if (!body.includes("query MaterializeViewBecomesRequest")) return route.fallback();
      return route.fulfill({ json: { data: { materializeViewBecomesRequest: true } } });
    });
    await openTablesPage(page);
    await openListRowDetail(page.locator("tr").filter({ hasText: "dim_pet" }).first());
    await clickHeadAction(page.getByTestId("table-read-view-edit").first(), 15_000);
    await expect(page.getByTestId("materialize-request-notice")).toContainText(
      "Saving sends a request",
      { timeout: 30_000 },
    );
    await shot("view-form");
  });
}
