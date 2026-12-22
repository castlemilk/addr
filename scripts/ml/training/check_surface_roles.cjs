const { chromium } = require("playwright");
const assert = require("node:assert/strict"),
  path = require("node:path"),
  url = require("node:url");
const base = path.resolve("docs/roof-model-loops/surface-roles"),
  work = path.resolve(".run/roof-model-loop/surface-roles");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await browser.newPage({ viewport: { width: 1300, height: 980 } });
    p.setDefaultTimeout(60000);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const ready = async (k) =>
      p.waitForFunction((v) => document.body.dataset.ready === v, k);
    await p.goto(url.pathToFileURL(path.join(base, "index.html")).href);
    await ready("231");
    assert.equal(await p.locator("#select option").count(), 24);
    const save = async (k) => {
      await ready(k);
      await p.locator("main").screenshot({ path: path.join(base, k + ".png") });
    };
    await save("231");
    await p.locator("#next").click();
    await ready("230");
    await save("230");
    await p.locator("#next").click();
    await ready("239");
    await p.locator("#failed").click();
    await save("239");
    await p.locator("#batch").selectOption("bad");
    const bad = await p
      .locator("#select option")
      .evaluateAll((ns) => ns.map((n) => n.value));
    assert.equal(bad.length, 8);
    for (const id of bad) {
      await p.locator("#select").selectOption(id);
      await ready(id);
      assert.equal(await p.locator("figure").count(), 3);
    }
    await p.locator("#batch").selectOption("win");
    await ready("217");
    await p.locator("#left").click();
    await save("217");
    await p.locator("#align").click();
    await ready("217");
    await p.locator("#wide").click();
    await ready("217");
    await p.locator("#marks").click();
    await ready("217");
    await p.reload();
    await ready("217");
    await p.locator("#batch").selectOption("levels");
    await ready("H22c");
    await save("H22c");
    assert.equal(await p.locator("#chips .chip").count(), 1);
    await p.locator("#select").selectOption("H24b");
    await save("H24b");
    await p.locator("#batch").selectOption("all");
    assert.equal(await p.locator("#select option").count(), 204);
    await p.locator("#select").selectOption("236");
    await ready("236");
    await p.setViewportSize({ width: 390, height: 844 });
    await p.screenshot({ path: path.join(work, "phone.png") });
    assert(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await p.evaluate(() => {
      data["217"].picture = "missing-image.png";
    });
    await p.locator("#select").selectOption("217");
    await p
      .getByText("source photo is unavailable", { exact: false })
      .waitFor();
    await p.locator("#select").selectOption("230");
    await ready("230");
    assert.deepEqual(errors, []);
    console.log(
      "OK. 204 records, 24 priority cases, 8 expansions, changed roof, levels, original map, wider photo, overlay toggle, reload, mobile, missing and recovery",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
