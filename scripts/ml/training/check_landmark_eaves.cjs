const { chromium } = require("playwright");
const { resolve } = require("path");
const { pathToFileURL } = require("url");
const assert = require("node:assert/strict");
const url = pathToFileURL(
  resolve("docs/roof-model-loops/landmark-eaves/index.html"),
).href;
const dir = "docs/roof-model-loops/landmark-eaves/";
const work = ".run/roof-model-loop/landmark-eaves/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1290, height: 950 },
    });
    let errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(url);
    assert.equal(await page.locator("figure").count(), 3);
    assert.equal(await page.locator("figure.failed").count(), 0);
    await page.locator("#board").screenshot({ path: dir + "preview.png" });
    for (const [tab, id] of [
      ["parts", "V16"],
      ["parts", "V28"],
      ["parts", "V36"],
      ["parts", "V38"],
      ["corpus", "V37"],
      ["shift", "224"],
      ["shift", "242"],
      ["shift", "247"],
      ["shift", "318"],
      ["shift", "249"],
      ["shift", "106"],
      ["shift", "118"],
      ["shift", "162"],
      ["shift", "88"],
      ["shift", "177"],
      ["shift", "167"],
      ["shift", "194"],
      ["shift", "170"],
      ["shift", "192"],
      ["shift", "82"],
      ["shift", "232"],
      ["shift", "241"],
      ["edited", "312"],
      ["edited", "307"],
      ["accepted", "82"],
      ["new", "H02"],
      ["new", "H18"],
      ["new", "H07"],
    ]) {
      await page.locator('button[data-group="' + tab + '"]').click();
      await page.selectOption("#pick", id);
      await page.waitForFunction(
        () => Array.from(document.querySelectorAll("image")).length === 3,
      );
      assert.equal(await page.locator("figure.failed").count(), 0);
      await page
        .locator("#board")
        .screenshot({ path: work + "screen-" + id + ".png" });
    }
    await page.reload();
    assert.equal(await page.inputValue("#pick"), "H07");
    assert.equal(
      await page.evaluate(() => {
        let n = 0;
        for (const [key] of groups) {
          for (const row of rows(key)) {
            choose(key, row.id);
            if (
              document.querySelectorAll("image").length !== 3 ||
              document
                .querySelector("svg")
                .getAttribute("viewBox")
                .includes("NaN")
            )
              throw Error(row.id);
            n++;
          }
        }
        return n;
      }),
      327,
    );
    await page.click("#next");
    await page.click("#toggle");
    await page.click("#hide");
    assert.equal(await page.locator("polygon").count(), 0);
    await page.setViewportSize({ width: 390, height: 815 });
    await page.click('[data-group="corpus"]');
    await page.selectOption("#pick", "V12");
    await page.screenshot({ path: work + "mobile.png" });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await page.evaluate(() => {
      item = { ...item, photo: "missing.png" };
      draw();
    });
    await page
      .locator("figure.failed")
      .first()
      .waitFor({ state: "attached", timeout: 3000 });
    await page.evaluate(() => {
      db.rows.length = 0;
      choose("corpus");
    });
    assert(await page.isVisible("#empty"));
    assert.deepEqual(errors, []);
    console.log(
      "PASS desktop, phone, navigation, empty, reload, missing aerial",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
