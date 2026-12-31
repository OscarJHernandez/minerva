import { expect, test, type Page } from "@playwright/test";

/**
 * Logging in leads into the app. The header links to the chat and the workbench, and the browser prefetches those
 * links while the visitor is still logged out, when the answer is "go to /login". A client-side navigation after
 * login reused that answer and showed the login form again, with no error.
 */
const PASSWORD = "a-long-test-password-1";

async function submit(page: Page, email: string, button: "Log in" | "Create account") {
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: button }).click();
}

async function openLoggedOut(page: Page, path: string) {
  // The prefetched answers must be in before the form is sent, otherwise the test could pass by luck.
  await page.goto(path);
  await page.waitForLoadState("networkidle");
}

async function expectChat(page: Page, email: string) {
  await expect(page).toHaveURL(/localhost:3131\/$/);
  await expect(page.getByLabel("Message", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Password")).toHaveCount(0);
  await expect(page.getByRole("banner")).toContainText(email);
}

test("registering, then logging in, opens the chat or the page that was asked for", async ({
  page,
}) => {
  const email = `login-${Date.now()}-${Math.floor(Math.random() * 1e6)}@example.com`;

  await openLoggedOut(page, "/register");
  await submit(page, email, "Create account");
  await expectChat(page, email);

  await page.context().clearCookies();
  await openLoggedOut(page, "/");
  await expect(page).toHaveURL(/\/login$/);
  await submit(page, email, "Log in");
  await expectChat(page, email);

  await page.context().clearCookies();
  await openLoggedOut(page, "/workbench");
  await expect(page).toHaveURL(/\/login\?next=%2Fworkbench$/);
  await submit(page, email, "Log in");
  await expect(page).toHaveURL(/localhost:3131\/workbench$/);
  await expect(page.getByLabel("Password")).toHaveCount(0);
});

test("a wrong password stays on the form and says so", async ({ page }) => {
  await openLoggedOut(page, "/login");
  await submit(page, "nobody@example.com", "Log in");
  await expect(page.getByText("Invalid email or password.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Log in" })).toBeEnabled();
  await expect(page).toHaveURL(/\/login$/);
});
