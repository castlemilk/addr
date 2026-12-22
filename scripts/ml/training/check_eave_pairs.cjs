const { chromium } = require("playwright");
const path = require("node:path"),
  { pathToFileURL: url } = require("node:url");
const assert = require("node:assert/strict");
const folder = path.resolve("docs/roof-model-loops/eave-pairs"),
  work = path.resolve(".run/roof-model-loop/eave-pairs");
(async () => {
  const b = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await b.newPage({ viewport: { width: 1250, height: 920 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("requestfailed", (r) => {
      if (
        !r.url().includes("deliberate-error") &&
        r.failure()?.errorText !== "net::ERR_ABORTED"
      )
        errors.push([r.url(), r.failure()?.errorText]);
    });
    const see = async () => {
      await page.evaluate(async () => {
        await Promise.all(
          [...document.querySelectorAll("image")].map((e) => {
            let im = new Image();
            im.src = e.href.baseVal;
            return im.decode();
          }),
        );
      });
    };
    const capture = async (file) => {
      await see();
      await page.screenshot({ path: file, animations: "disabled" });
    };
    const ss = async (title) => capture(path.join(work, title + ".png"));
    const count = () => page.locator(".tile").count();
    const title = () => page.locator("#title").textContent();
    await page.goto(url(path.join(folder, "index.html")).href);
    await see();
    assert.equal(await count(), 114);
    console.log(await title(), await page.locator("#caption").textContent());
    await capture(path.join(folder, "preview.png"));
    for (const [grp, n] of Object.entries({
      withheld: 2,
      corners: 30,
      offset: 78,
      weak: 33,
      close: 3,
      accepted: 134,
      edited: 56,
      new: 27,
      checks: 46,
      old: 50,
      all: 313,
      local: 190,
    })) {
      await page.selectOption("#group", grp);
      assert.equal(await count(), n);
    }
    await page.selectOption("#group", "withheld");
    assert.deepEqual(
      await page
        .locator(".tile")
        .evaluateAll((ns) => ns.map((n) => n.dataset.id)),
      ["310", "312"],
    );
    await page.selectOption("#group", "all");
    assert(
      await page.evaluate(() =>
        [...document.querySelectorAll(".tile")].every(
          (t) =>
            db.rows.filter((r) => r.id === t.dataset.id && r.photo).length ===
            1,
        ),
      ),
    );
    await page.selectOption("#group", "local");
    await page.selectOption("#group", "offset");
    await page.selectOption("#mode", "photosides");
    assert.match(
      await page.locator("#paired").textContent(),
      /58 misses.*62 misses/,
    );
    await page.selectOption("#group", "local");
    await page.selectOption("#mode", "motion");
    await page.click("#t-111");
    assert((await title()).startsWith("111"));
    await see();
    await page.reload();
    assert.equal(await page.inputValue("#mode"), "motion");
    assert((await title()).startsWith("111"));
    await page.evaluate(() => scrollTo(0, 0));
    await ss("aligned");
    await page
      .locator("#photos")
      .screenshot({ path: path.join(folder, "alignment-111.png") });
    await page.click("#wide");
    await page.click("#ref");
    assert.equal(await page.locator("svg path").count(), 2);
    await page.click("#ref");
    await page.click("#wide");
    await page.click('[data-jump="241"]');
    assert.equal(await page.inputValue("#mode"), "safe");
    await see();
    await page
      .locator("#photos")
      .screenshot({ path: path.join(folder, "rear-241.png") });
    await page.click("#next");
    await page.click("#prev");
    assert((await title()).startsWith("241"));
    await page.selectOption("#stat", "coverage");
    await page.fill("#query", "00noresult");
    assert.equal(await count(), 0);
    assert.equal(await title(), "No matching roofs");
    await page.fill("#query", "");
    await page.click('[data-jump="236"]');
    await see();
    assert.equal(await page.locator("#stat").isDisabled(), true);
    await page.click('[data-jump="R6fb46"]');
    await see();
    assert.equal(await count(), 27);
    assert.equal(await page.locator(".unscored.tile").count(), 12);
    await page.selectOption("#mode", "colour");
    await see();
    assert.match(
      await page.locator("#paired").textContent(),
      /3 misses.*0 misses · 0 false additions · 1 false cuts/,
    );
    await page
      .locator("#photos")
      .screenshot({ path: path.join(folder, "blind-colour.png") });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.click('[data-jump="241"]');
    await page.evaluate(() => scrollTo(0, 0));
    await ss("mobile");
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await page.click("#jump");
    await ss("mobile-map");
    await page.evaluate(() =>
      document
        .querySelector("image")
        .setAttribute("href", "deliberate-error.png"),
    );
    await page.waitForFunction(
      () =>
        document.querySelector(".caption").textContent.includes("unavailable"),
      null,
      { timeout: 2000 },
    );
    assert.deepEqual(errors, []);
    console.log(
      "PASS · Desktop and mobile · 13 groups · reload · overlays · unavailable · empty search · 12 unscored",
    );
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
