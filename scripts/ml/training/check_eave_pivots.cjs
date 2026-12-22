const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  { resolve } = require("path"),
  assert = require("node:assert/strict");
const out = "docs/roof-model-loops/eave-pivots/",
  work = ".run/roof-model-loop/eave-pivots/";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
        viewport: { width: 1220, height: 956 },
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
    await shot("lower-eave");
    assert.equal(await page.locator("#pick option").count(), 623);
    assert.match(await page.locator("#sheet").innerText(), /95.57%/);
    await page.selectOption("#mode", "registration");
    await shot("alignment");
    assert.match(await page.locator("#sheet").innerText(), /0.86 m/);
    assert.equal(await page.locator("#sheet circle").count(), 4);
    for (const [key, name] of Object.entries({
      208: "preview",
      247: "return",
      104: "control",
      test0043: "blocked",
      test0069: "false-cut",
      test0183: "largest-loss",
      test0014: "corner",
      H25a: "partial",
    })) {
      await page.selectOption("#pick", key);
      await shot(
        name,
        ["preview", "blocked", "return", "corner"].includes(name) ? out : work,
      );
    }
    await page.selectOption("#filter", "focus");
    await ready();
    assert.equal(await page.locator("#pick option").count(), 27);
    await page.click('[data-id="208"]');
    await ready();
    await page.reload();
    await ready();
    assert.equal(await page.inputValue("#pick"), "208");
    assert.match(await page.locator("#sheet").innerText(), /98.03%/);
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
      "Verified all groups, toggles, identical extents, missing file and reload at desktop and mobile widths.",
    );
    // Review every changed location at native pixel scale. The same BBox is used for both drawings.
    await page.setViewportSize({ width: 1200, height: 1250 });
    const count = await page.evaluate(async () => {
      const rows = JSON.parse(document.querySelector("#data").textContent);
      let out = [];
      for (const [k, r] of Object.entries(rows)) {
        for (const layer of ["final", "tilt", "trial"]) {
          if (
            !r.values[layer].changed ||
            (layer !== "final" &&
              JSON.stringify(r.drawings[layer]) ===
                JSON.stringify(r.drawings.final))
          )
            continue;
          const a = r.drawings.before[0],
            b = r.drawings[layer][0];
          const diff = [...a, ...b].filter(
            (p) =>
              !(
                a.some((q) => q[0] === p[0] && q[1] === p[1]) &&
                b.some((q) => q[0] === p[0] && q[1] === p[1])
              ),
          );
          const box = diff.length ? diff : b;
          const x = box.map((p) => p[0]),
            y = box.map((p) => p[1]),
            cx = (Math.min(...x) + Math.max(...x)) / 2,
            cy = (Math.min(...y) + Math.max(...y)) / 2,
            d = Math.max(
              126,
              Math.max(...x) - Math.min(...x) + 26,
              Math.max(...y) - Math.min(...y) + 26,
            );
          const line = (pts, c) =>
            '<path d="M' +
            pts.map((p) => p.join(",")).join("L") +
            'Z" stroke="' +
            c +
            '" fill="none" stroke-width="1.6" vector-effect="non-scaling-stroke"/>';
          out.push(
            '<div style="width:194px"><b>' +
              k +
              " · " +
              layer +
              '</b><svg width="194" height="194" viewBox="' +
              [cx - d / 2, cy - d / 2, d, d].join(" ") +
              '"><image width="' +
              r.size[0] +
              '" height="' +
              r.size[1] +
              '" href="' +
              r.src +
              '"/>' +
              line(a, "#ff925e") +
              line(b, "#30f4cf") +
              "</svg></div>",
          );
        }
      }
      document.body.style =
        "width:1200px;padding:0;display:grid;grid-template-columns:repeat(6,194px);gap:4px;font-size:13px";
      document.body.innerHTML = out.join("");
      return out.length;
    });
    await page.waitForLoadState("load");
    await page.screenshot({ path: work + "all-changes.png", fullPage: true });
    console.log("Reviewed outputs", count);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
