const { chromium } = require("playwright"),
  path = require("path"),
  url = require("url"),
  assert = require("node:assert/strict");
const work = path.resolve(".run/roof-model-loop/canopy-spans");
const base = path.resolve("docs/roof-model-loops/canopy-spans");
const root = url.pathToFileURL(path.join(base, "index.html")).href;
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1320, height: 930 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const ready = (k) =>
      page.waitForFunction((v) => document.body.dataset.ready === v, k, {
        timeout: 14000,
      });
    const visit = async (g, k) => {
      await page.locator("#batch").selectOption(g);
      await page.locator("#select").selectOption(k);
      await ready(k);
    };
    const click = async (id, k) => {
      await page.locator("#" + id).click();
      await ready(k);
    };
    const save = async (id, k, dir = base) => {
      await ready(k);
      await page
        .locator("main")
        .screenshot({ path: path.join(dir, id + ".png") });
    };
    await page.goto(root);
    await ready("230");
    for (const k of ["230", "231", "227", "233", "213"]) {
      await page.locator("#select").selectOption(k);
      await save(k, k);
      await click("bare", k);
      assert.equal(await page.locator("svg path").count(), 0);
      await click("model", k);
      assert.equal(await page.locator("figure").count(), 3);
      await click("wide", k);
      await save(k + "-wide", k, work);
      await click("wide", k);
      await click("manual", k);
      await click("older", k);
    }
    await page.reload();
    await ready("213");
    await click("prev", "233");
    await click("next", "213");
    await visit("multiple", "230");
    assert.equal(await page.locator("#select option").count(), 24);
    await click("withheld", "230");
    await click("unshift", "230");
    await visit("rejected", "76");
    const cases = await page
      .locator("#select option")
      .evaluateAll((ls) => ls.map((o) => o.value));
    assert.equal(cases.length, 8);
    for (const id of cases) {
      await page.locator("#select").selectOption(id);
      await ready(id);
      await save("reject-" + id, id, id === "76" || id === "218" ? base : work);
      await click("model", id);
      await click("bare", id);
    }
    for (const [group, k, tag] of [
      ["extra", "H22c/raw", "archive"],
      ["checks", "H24b/intact", "archive-error"],
      ["checks", "254/obscured2", "stress"],
      ["checks", "262/intact-setback", "step"],
      ["edited", "247", "corner"],
    ]) {
      await visit(group, k);
      await save(tag, k, tag === "stress" || tag === "corner" ? base : work);
    }
    for (let [group, count] of [
      ["edited", 56],
      ["accepted", 134],
    ]) {
      await page.locator("#batch").selectOption(group);
      const keys = await page
        .locator("#select option")
        .evaluateAll((ns) => ns.map((n) => n.value));
      assert.equal(keys.length, count);
      const missing = await page.evaluate(async (ids) => {
        let bad = [];
        await Promise.all(
          ids.map(
            (k) =>
              new Promise((done) => {
                const im = new Image();
                im.onload = () => {
                  if (!im.naturalWidth) bad.push(k);
                  done();
                };
                im.onerror = () => {
                  bad.push(k);
                  done();
                };
                im.src = items[k].source;
              }),
          ),
        );
        return bad;
      }, keys);
      assert.deepEqual(missing, []);
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await visit("focus", "230");
    await page.screenshot({
      path: path.join(work, "phone.png"),
      fullPage: true,
    });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await page.evaluate(() => {
      items["230"].source = "missing-test-chip.png";
      draw();
    });
    await ready("error");
    assert(await page.locator("#error").isVisible());
    await page.reload();
    await ready("230");
    assert.deepEqual(errors, []);
    console.log(
      "OK. 190 local photos, 5 drafts, 8 rejections, simulations, mobile, errors and reload.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
