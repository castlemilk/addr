const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  { resolve } = require("path"),
  assert = require("node:assert/strict");
const out = "docs/roof-model-loops/run-offsets/",
  work = ".run/roof-model-loop/run-offsets/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
        viewport: { width: 1220, height: 950 },
      }),
      errors = [];
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const ready = async () => {
      await page.waitForFunction(
        () => document.querySelectorAll("figure svg image").length === 3,
      );
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      assert.equal(
        new Set(
          await page
            .locator("svg")
            .evaluateAll((a) => a.map((s) => s.getAttribute("viewBox"))),
        ).size,
        1,
      );
      await page.evaluate(
        () =>
          new Promise((r) =>
            requestAnimationFrame(() => requestAnimationFrame(r)),
          ),
      );
    };
    const shot = async (file, dir = out) => {
      await ready();
      await page.locator("#sheet").screenshot({ path: dir + file + ".png" });
    };
    await page.goto(pathToFileURL(resolve(out + "index.html")).href);
    await shot("preview");
    assert.equal(await page.locator("#pick option").count(), 405);
    assert.match(await page.locator("#sheet").innerText(), /95.57%/);
    for (const [key, name] of Object.entries({
      231: "levels",
      140: "worst",
      104: "cut",
      310: "photo",
      probe0139: "conflict",
      219: "control",
      probe0007: "paired",
      probe0141: "recovery",
    })) {
      await page.click('[data-id="235"]');
      await page.selectOption("#pick", key);
      await shot(name, ["levels", "cut", "photo"].includes(name) ? out : work);
    }
    await page.selectOption("#filter", "focus");
    await ready();
    assert.equal(await page.locator("#pick option").count(), 27);
    await page.click('[data-id="231"]');
    await ready();
    await page.reload();
    await ready();
    assert.equal(await page.inputValue("#pick"), "231");
    assert.match(await page.locator("#sheet").innerText(), /Likely levels/);
    await page.click("#hide");
    await ready();
    assert.equal(await page.locator("svg path").count(), 0);
    await page.click("#hide");
    await page.click("#wide");
    await page.click("#reference");
    await ready();
    assert((await page.locator("path[stroke-dasharray]").count()) > 0);
    await page.selectOption("#mode", "ref");
    await ready();
    await page.setViewportSize({ width: 390, height: 842 });
    await shot("phone", work);
    await page.route("**/*.png", (r) => r.abort());
    await page.reload();
    await page.getByText(/Aerial unavailable/).waitFor({ timeout: 10000 });
    await page.unroute("**/*.png");
    await page.reload();
    await ready();
    assert.deepEqual(errors, []);
    console.log(
      "Verified cases, identical bounds, toggle states, missing imagery and reload at desktop and mobile widths.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
