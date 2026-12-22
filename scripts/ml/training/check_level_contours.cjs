const { chromium } = require("playwright");
const { resolve } = require("path"),
  { pathToFileURL } = require("url"),
  assert = require("node:assert/strict");
const dir = "docs/roof-model-loops/level-contours/",
  work = ".run/roof-model-loop/level-contours/",
  url = pathToFileURL(resolve(dir + "index.html")).href;
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1290, height: 1050 },
    });
    const errors = [];
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e);
    });
    const ready = async () => {
      await page.waitForFunction(
        () => document.querySelectorAll("figure.loaded").length === 3,
        null,
        { timeout: 3000 },
      );
      assert.equal(await page.locator("figure.failed").count(), 0);
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
    };
    await page.goto(url);
    await ready();
    await page.locator("#board").screenshot({ path: dir + "preview.png" });
    await page.locator("#hide").click();
    assert.equal(await page.locator("svg g:visible").count(), 0);
    await page.locator("#hide").click();
    await page.locator("#wide").click();
    await ready();
    await page.locator("#wide").click();
    for (const [tab, id, mode, file] of [
      ["focus", "307", "checked"],
      ["focus", "219", "best", "corner"],
      ["focus", "226", "read"],
      ["focus", "234", "read"],
      ["focus", "230", "read"],
      ["focus", "80", "conflict", "contact"],
      ["focus", "141", "read"],
      ["focus", "135", "read"],
      ["focus", "178", "read"],
      ["focus", "247", "read"],
      ["missing", "219", "checked"],
      ["edited", "250", "checked"],
      ["accepted", "78", "corner"],
      ["levels", "T01a", "levels", "levels"],
      ["levels", "H22b", "levels"],
      ["primary", "H22b-primary", "growth", "cover"],
      ["damage", "H24a-step", "checked"],
      ["intact", "H25a-intact", "checked"],
    ]) {
      await page.selectOption("#set", tab);
      await page.selectOption("#case", id);
      await page.selectOption("#mode", mode);
      await ready();
      assert.equal(await page.inputValue("#case"), id);
      await page
        .locator("#board")
        .screenshot({
          path:
            (file ? dir + file : work + "board-" + id + "-" + mode) + ".png",
        });
    }
    await page.reload();
    await ready();
    assert.equal(await page.inputValue("#case"), "H25a-intact");
    await page.setViewportSize({ width: 390, height: 844 });
    await page.selectOption("#set", "focus");
    await ready();
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: work + "mobile.png", fullPage: true });
    await page.locator("#next").click();
    await page.locator("#prev").click();
    await ready();
    await page.evaluate(() => {
      document.querySelector("#case").selectedIndex = -1;
      document.querySelector("#case").dispatchEvent(new Event("change"));
    });
    assert.equal(await page.textContent("#name"), "No matching roof");
    await page.selectOption("#case", "307");
    await ready();
    await page.evaluate(() =>
      document.querySelector("image").setAttribute("href", "absent-file.png"),
    );
    await page.waitForSelector("figure.failed", { timeout: 2000 });
    assert.deepEqual(errors, []);
    console.log(
      "Desktop and mobile, toggles, 8 groups, reload, empty and missing photos passed.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
