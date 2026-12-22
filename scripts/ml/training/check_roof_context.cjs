const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  { resolve } = require("path"),
  assert = require("node:assert/strict");
const out = "docs/roof-model-loops/roof-context/",
  work = ".run/roof-model-loop/roof-context/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1260, height: 1050 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const ready = async () => {
      await page.waitForFunction(
        () => document.querySelectorAll("figure.loaded").length === 3,
        null,
        { timeout: 4000 },
      );
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
    };
    const screen = async (f) => {
      await ready();
      await page.locator("#sheet").screenshot({ path: out + f + ".png" });
    };
    await page.goto(pathToFileURL(resolve(out + "index.html")).href);
    await ready();
    assert.equal(await page.locator("#case option").count(), 236);
    const choose = async (id) => {
      await page.selectOption("#case", id);
      await ready();
    };
    assert.equal(await page.inputValue("#case"), "281");
    await screen("preview");
    await page.click("#gaps");
    await ready();
    assert.equal(await page.locator("svg mask").count(), 6);
    await screen("ricky-gaps");
    await page.click("#gaps");
    await ready();
    await page.click("#toggle");
    await ready();
    assert.equal(await page.locator("svg path").count(), 0);
    await page.click("#toggle");
    await page.click("#ref");
    await ready();
    assert.equal(await page.locator("path[stroke-dasharray]").count(), 6);
    await page.click("#ref");
    await page.click("#wide");
    await ready();
    await page.click("#wide");
    await ready();
    await choose("277");
    await screen("morelle");
    await page.reload();
    await ready();
    assert.equal(await page.inputValue("#case"), "277");
    await choose("307");
    await page.selectOption("#mode", "sources");
    await screen("hawthory");
    await choose("240");
    await page.selectOption("#mode", "surface");
    await screen("macmillan");
    await page.click("#alt");
    await ready();
    assert.match(await page.locator("#scope").innerText(), /Second/);
    await page.selectOption("#mode", "safe");
    await ready();
    await page.selectOption("#set", "shape");
    assert.equal(await page.locator("#case option").count(), 27);
    await choose("227");
    await page.click("#gaps");
    await screen("greenville");
    await page.click("#gaps");
    await page.selectOption("#set", "translation");
    assert.equal(await page.locator("#case option").count(), 6);
    await page.selectOption("#set", "pending");
    assert.equal(await page.locator("#case option").count(), 30);
    await page.selectOption("#set", "risk");
    assert.equal(await page.locator("#case option").count(), 3);
    await page.fill("#find", "zzzzzzzz");
    assert(await page.isVisible("#empty"));
    await page.click("#reset");
    await ready();
    await page.selectOption("#mode", "change");
    await choose("H22d");
    await screen("north");
    await choose("302");
    assert.equal(
      await page.locator("#warning").innerText(),
      "No wide detection",
    );
    await page.setViewportSize({ width: 390, height: 830 });
    await choose("X26");
    await page.selectOption("#mode", "safe");
    await page.click("#alt");
    await ready();
    await page.screenshot({ path: work + "mobile.png", fullPage: true });
    await choose("X4");
    assert(await page.isDisabled("#alt"));
    await page.evaluate(() => {
      const img = document.querySelector("image");
      img.setAttribute("href", "./missing-local-aerial.png");
    });
    await page.waitForSelector("figure.failed .missing", { timeout: 3500 });
    await page.click("#next");
    await ready();
    assert.deepEqual(errors, []);
    console.log(
      "Desktop, mobile, empty, failure, recovery, references and local reload passed",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
