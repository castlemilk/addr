const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  { resolve } = require("path"),
  assert = require("node:assert/strict");
const out = "docs/roof-model-loops/eave-intersections/",
  work = ".run/roof-model-loop/eave-intersections/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
        viewport: { width: 1232, height: 970 },
      }),
      errors = [];
    page.on("pageerror", (err) => {
      errors.push(err.message);
      console.error(err.message);
    });
    const ready = async () => {
      await page.waitForFunction(
        () => document.querySelectorAll("figure.loaded").length === 3,
        null,
        { timeout: 10000 },
      );
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      assert.equal(
        await page.evaluate(
          () =>
            new Set(
              [...document.querySelectorAll("svg")].map(
                (s) =>
                  s.getAttribute("viewBox") +
                  " " +
                  s.querySelector("image").getAttribute("href"),
              ),
            ).size,
        ),
        1,
      );
    };
    const choose = async (key, value) => {
      await page.selectOption("#" + key, value);
      await ready();
    };
    const screen = async (name, save = true) => {
      await ready();
      await page.locator("#sheet").screenshot({
        path: (save ? out : work) + name + ".png",
        animations: "disabled",
      });
    };
    const url = pathToFileURL(resolve(out + "index.html")).href;
    await page.goto(url);
    await ready();
    assert.equal(await page.inputValue("#case"), "219");
    assert.equal(await page.locator("#case option").count(), 236);
    assert((await page.locator("#summary").innerText()).includes("45 → 44"));
    await screen("preview");
    await page.click("#peers");
    await screen("neighbours");
    assert((await page.locator("#extra").innerText()).includes("0.46 m"));
    await page.click("#peers");
    await choose("view", "direct");
    await screen("direct");
    await choose("scale", "roof");
    await choose("view", "reference");
    await screen("whole");
    await choose("scale", "wide");
    await page.click("#other");
    await screen("context", false);
    await page.click("#hide");
    await ready();
    assert.equal(await page.locator("svg path").count(), 0);
    await page.click("#hide");
    await page.click("#ref");
    await ready();
    assert((await page.locator("svg path").count()) > 6);
    await choose("case", "208");
    await choose("view", "audit");
    await screen("draft");
    await page.reload();
    await ready();
    assert.equal(await page.inputValue("#case"), "208");
    assert.equal(await page.inputValue("#view"), "plain");
    await choose("case", "H22b");
    await screen("grass");
    await choose("case", "224");
    await screen("setback", false);
    await choose("case", "227");
    await choose("view", "reference");
    await screen("greenville", false);
    for (const [id, n] of Object.entries({
      both: 12,
      inward: 9,
      outward: 5,
      edited: 56,
      accepted: 134,
      archive: 46,
      veto: 8,
      target: 27,
    })) {
      await choose("scope", id);
      assert.equal(await page.locator("#case option").count(), n);
    }
    for (const k of await page
      .locator("#case option")
      .evaluateAll((arr) => arr.map((x) => x.value))) {
      await choose("case", k);
      if (k === "231") {
        await choose("view", "reference");
        await page.click("#ref");
        await screen("two-sides");
      }
    }
    await page.click("#next");
    await ready();
    assert.equal(await page.inputValue("#case"), "219");
    await page.setViewportSize({ width: 390, height: 820 });
    await screen("narrow", false);
    await page.route("**/*.png", (route) => route.abort());
    await page.reload();
    await page.waitForFunction(
      () => document.querySelectorAll("figure.failed").length === 3,
      null,
      { timeout: 5000 },
    );
    await page.unroute("**/*.png");
    await page.reload();
    await ready();
    assert.deepEqual(errors, []);
    console.log(
      "Passed. All 27 target views, 8 groups, shared frame, 208 draft, controls, reference, hide, reload, mobile and missing-photo recovery.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
