const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  { resolve } = require("path"),
  assert = require("node:assert/strict");
const dir = "docs/roof-model-loops/roof-axes/",
  work = ".run/roof-model-loop/roof-axes/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1240, height: 900 },
    });
    let errors = [];
    page.on("pageerror", (e) => errors.push(e.stack));
    await page.goto(pathToFileURL(resolve(dir + "index.html")).href);
    const choose = async (id, mode) => {
      await page.selectOption("#choice", id);
      await page.selectOption("#compare", mode);
      await page.evaluate(async () => {
        const src = document.querySelector("image").getAttribute("href");
        const image = new Image();
        image.src = src;
        await image.decode();
      });
      assert.equal(await page.locator("svg").count(), 3);
      assert.equal(await page.locator("#bad").textContent(), "");
    };
    const shot = async (name) =>
      page.locator("#card").screenshot({ path: dir + name + ".png" });
    await choose("235", "diagnostic");
    await shot("preview");
    await page.click("#detail");
    await page.click("#overlay");
    await shot("eave");
    await page.click("#detail");
    await page.click("#overlay");
    await page.reload();
    assert.equal(await page.locator("#choice").inputValue(), "235");
    assert.equal(await page.locator("#compare").inputValue(), "diagnostic");
    await page.click("#hide");
    assert.equal(await page.locator("svg path").count(), 0);
    await page.click("#hide");
    await page.click("#zoom");
    await page.screenshot({ path: work + "wide.png" });
    await page.click("#zoom");
    for (const [id, mode, name] of [
      ["217", "diagnostic", "tree"],
      ["217", "alignment", "alignment"],
      ["217", "alignedDraft", "aligned-draft"],
      ["310", "alignment", "unit-shift"],
      ["76", "alignment", "court-shift"],
      ["240", "diagnostic", "wing"],
      ["310", "diagnostic", "unit"],
      ["76", "trial", "courtyard"],
      ["101", "axes", "cover"],
      ["76", "final", "protected"],
      ["curve0000", "final", "curve"],
      ["curve0001", "final", "recess"],
      ["long0008", "final", "miss"],
    ]) {
      await choose(id, mode);
      if (mode === "alignment")
        assert.match(await page.locator("#note").textContent(), /shape stays/);
      await shot(name);
    }
    await page.click("#next");
    await page.click("#back");
    assert.equal(await page.locator("#choice").inputValue(), "long0008");
    await page.selectOption("#group", "all");
    assert.equal(await page.locator("#choice option").count(), 775);
    await choose("235", "final");
    await page.setViewportSize({ width: 390, height: 850 });
    assert.equal(
      await page.evaluate(() => document.body.scrollWidth <= window.innerWidth),
      true,
    );
    await page.screenshot({ path: work + "mobile.png", fullPage: false });
    await page.setViewportSize({ width: 1200, height: 900 });
    for (const g of await page
      .locator("#group option")
      .evaluateAll((nodes) => nodes.map((n) => n.value))) {
      await page.selectOption("#group", g);
      assert.ok((await page.locator("#choice option").count()) > 0);
    }
    await page.waitForTimeout(120);
    assert.deepEqual(errors, []);
    console.log(
      "Verified 775 comparison rows, filters, reload, context, details, mobile and raw photo",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
