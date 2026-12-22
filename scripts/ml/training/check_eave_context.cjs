const { chromium } = require("playwright"),
  { resolve } = require("node:path"),
  { pathToFileURL } = require("node:url"),
  assert = require("node:assert/strict");
const folder = "docs/roof-model-loops/eave-context/",
  work = ".run/roof-model-loop/eave-context/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1420, height: 890 },
      deviceScaleFactor: 1,
    });
    let errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(pathToFileURL(resolve(folder + "index.html")).href);
    const choose = async (k, m) => {
      await page.selectOption("#choice", k);
      if (m) await page.selectOption("#mode", m);
      await page.waitForFunction(
        () => !document.querySelector("#loading").textContent,
      );
      await page.evaluate(async () => {
        const img = new Image();
        img.src = document.querySelector("image").getAttribute("href");
        await img.decode();
      });
      assert.equal(await page.locator("#bad").innerText(), "");
      assert.equal(await page.locator("svg").count(), 4);
    };
    const shot = async (file) =>
      page.locator("#card").screenshot({ path: file + ".png" });
    assert.equal(await page.locator("#choice option").count(), 190);
    await choose("235", "review");
    await shot(folder + "235");
    await page.click("#offset");
    await page.click("#human");
    await shot(work + "235-map");
    await page.click("#offset");
    await page.click("#human");
    await page.click("#model");
    await shot(work + "235-model");
    await choose("217", "review");
    await shot(folder + "217");
    await page.click("#offset");
    await shot(work + "217-map");
    await page.click("#offset");
    await page.click("#wide");
    await shot(work + "wide");
    await page.click("#wide");
    await page.click("#hide");
    assert.equal(await page.locator("svg path").count(), 0);
    await page.click("#hide");
    await page.selectOption("#filter", "rank");
    assert.equal(await page.locator("#choice option").count(), 7);
    await page.selectOption("#filter", "all");
    await page.click("#human");
    for (let k of ["173", "209", "242", "247", "248"]) {
      await choose(k, "trial");
      await shot(work + "trial-" + k);
    }
    for (let k of ["214", "222", "230", "242", "310", "75", "76", "77"]) {
      await choose(k, "typed");
      await shot(work + "second-" + k);
    }
    for (let k of ["226", "229", "240", "247", "310"]) {
      await choose(k, "matched");
      await shot(work + "candidate-" + k);
    }
    await page.selectOption("#filter", "accepted");
    assert.equal(await page.locator("#choice option").count(), 134);
    await page.selectOption("#filter", "missing");
    assert.equal(await page.locator("#choice option").count(), 36);
    await page.reload();
    await choose("235", "review");
    await page.setViewportSize({ width: 390, height: 840 });
    assert.equal(
      await page.evaluate(() => document.body.scrollWidth <= innerWidth),
      true,
    );
    await page.screenshot({ path: work + "phone.png", fullPage: true });
    await page.route("**/*.png", (route) => route.abort());
    await page.reload();
    await page.waitForFunction(
      () => document.querySelector("#bad").textContent.includes("unavailable"),
      null,
      { timeout: 7000 },
    );
    assert.deepEqual(errors, []);
    console.log(
      "Verified review, 190 records, both trials, seven matches, filters, reload, mobile, unavailable imagery",
    );
  } finally {
    await browser.close();
  }
})();
