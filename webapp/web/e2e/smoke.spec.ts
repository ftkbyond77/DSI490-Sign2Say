import { expect, test, type Page } from "@playwright/test";

// every screen of the app (no back end running: the pages must show their own Thai "starting / retry" states, never crash)
const ROUTES = ["/", "/sign", "/sign/live", "/video", "/text", "/speak", "/chat", "/my-signs", "/vocab", "/classic", "/privacy", "/404-example"];

function watch(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

for (const route of ROUTES) {
  test(`opens ${route} without crashing`, async ({ page }) => {
    const errors = watch(page);
    const res = await page.goto(route, { waitUntil: "domcontentloaded" });
    expect(res?.status(), "HTTP status").toBe(200);
    await page.waitForLoadState("load");
    await page.waitForTimeout(1500);                     // effects, lazy chunks, first API probes
    await expect(page.locator("body")).not.toBeEmpty();
    // the error screen (app/error.tsx) must not be showing — except on the preview page, which shows the 404 design on purpose
    if (route !== "/404-example") await expect(page.getByText("มีบางอย่างไม่เป็นไปตามคาด")).toHaveCount(0);
    expect(errors, "uncaught page errors").toEqual([]);
  });
}

test("unknown URL → Thai 404 with its buttons", async ({ page }) => {
  const res = await page.goto("/no-such-page-xyz");
  expect(res?.status()).toBe(404);
  await expect(page.getByRole("heading", { name: "ไม่พบหน้าที่คุณกำลังหา" })).toBeVisible();
  await expect(page.getByRole("link", { name: "กลับหน้าแรก" })).toBeVisible();
  await expect(page.getByRole("button", { name: "ลองใหม่" })).toBeVisible();
  await page.getByRole("link", { name: "กลับหน้าแรก" }).click();
  await expect(page).toHaveURL(/\/$/);
});

test("/404-example switches between the 404 and error designs", async ({ page }) => {
  await page.goto("/404-example");
  await expect(page.getByRole("heading", { name: "ไม่พบหน้าที่คุณกำลังหา" })).toBeVisible();
  await page.getByRole("radio", { name: "Error" }).click();
  await expect(page.getByRole("heading", { name: /มีบางอย่างไม่เป็นไปตามคาด/ })).toBeVisible();
  await page.getByRole("button", { name: "ลองใหม่" }).click();
  await expect(page.getByRole("heading", { name: /มีบางอย่างไม่เป็นไปตามคาด/ })).toBeVisible();
});

test("offline banner appears and clears", async ({ page, context }) => {
  await page.goto("/privacy");
  await context.setOffline(true);
  await expect(page.getByText("ออฟไลน์", { exact: true })).toBeVisible();
  await context.setOffline(false);
  await expect(page.getByText("กลับมาออนไลน์แล้ว")).toBeVisible();
});

test("camera permission denied → Thai explanation, no crash", async ({ page }) => {
  const errors = watch(page);
  // make getUserMedia fail the way a browser does after the person clicks “Block”
  // the first-visit tutorial popup would cover the button: mark it as seen (components/tutorial/Tutorial.tsx)
  await page.addInitScript(() => { try { localStorage.setItem("thaislm.tutorial", "seen-v1"); } catch { /* ignore */ } });
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("Permission denied", "NotAllowedError"));
  });
  await page.goto("/sign");
  await page.getByRole("button", { name: /^เปิดกล้อง/ }).first().click();
  await expect(page.getByText(/ไม่ได้รับอนุญาตให้ใช้กล้อง/)).toBeVisible({ timeout: 45_000 });
  expect(errors).toEqual([]);
});
