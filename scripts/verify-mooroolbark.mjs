import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import puppeteer from "puppeteer-core";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const db = new DatabaseSync(
  "data/property-register/mooroolbark/current.sqlite",
  { readOnly: true },
);
const browser = await puppeteer.launch({
  executablePath:
    process.env.CHROME_PATH ||
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
  args: [
    "--no-sandbox",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
  ],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1380, height: 1060, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (message) => {
    if (
      /hydrat|server rendered HTML/i.test(message.text()) &&
      message.type() === "error"
    )
      errors.push(message.text());
  });
  const selected = '[aria-label="Selected property"]';
  const go = async (route) => {
    const response = await page.goto(base + route, {
      waitUntil: "networkidle2",
    });
    assert.equal(response.status(), 200, route);
  };
  await go("/mooroolbark");
  await page.waitForSelector(selected + " svg image");
  assert.equal(
    await page.$eval(selected + " h2", (node) => node.textContent),
    "27 Cambridge Road",
  );
  const counts = db
    .prepare(
      "SELECT count(*) total,count(surface) parcels,sum(roof_evidence) roofs,sum(address_result='both_sources') matches FROM coverage WHERE active AND numbered",
    )
    .get();
  assert.deepEqual(
    await page.$$eval(".mb-stats dd", (nodes) =>
      nodes.map((n) => Number(n.textContent.replaceAll(",", ""))),
    ),
    Object.values(counts),
  );
  await page.click(".mb-zones summary");
  assert.equal(
    await page.$$eval(".mb-zones tbody tr", (rows) =>
      rows.reduce(
        (n, row) => n + Number(row.cells[1].textContent.replaceAll(",", "")),
        0,
      ),
    ),
    counts.total,
  );
  await page.click(".mb-zones summary");
  const src = await page.$eval(selected + " svg image", (node) =>
    node.getAttribute("href"),
  );
  const original = await fetch(base + src);
  assert.equal(original.status, 200);
  assert.match(original.headers.get("content-type"), /image\/png/);
  assert.equal(
    createHash("sha256")
      .update(Buffer.from(await original.arrayBuffer()))
      .digest("hex"),
    new URL(src, base).searchParams.get("version"),
  );
  const toggle = async (label) => {
    const button = await page.waitForSelector(`button::-p-text(${label})`);
    await button.click();
  };
  await toggle("Tree crowns");
  await toggle("Roof lines and faces");
  await page.waitForSelector(
    'g[aria-label="Modelled roof faces and lines"] polyline',
  );
  const graph = db
    .prepare(
      "SELECT json_array_length(g.geometry,'$.edges') edges,json_array_length(g.geometry,'$.faces') faces FROM site_graph s JOIN roof_graph g ON s.roof=g.roof JOIN coverage c ON c.surface=s.surface WHERE c.pfi=50999467",
    )
    .get();
  assert.equal(
    await page.$$eval("svg g polyline", (nodes) => nodes.length),
    graph.edges,
  );
  assert.equal(
    await page.$$eval("svg g polygon", (nodes) => nodes.length),
    graph.faces,
  );
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: process.env.SCREENSHOT });
  await toggle("Source image");
  assert.equal(await page.$(selected + " svg image"), null);
  await toggle("Source image");
  const crmLink = await page.$eval("a.mb-local", (el) =>
    el.getAttribute("href"),
  );
  const outer = db
    .prepare(
      `SELECT pfi,title FROM coverage c WHERE active AND numbered AND address_result='both_sources'
     AND lat < -37.79 AND NOT EXISTS(SELECT 1 FROM local_link l WHERE l.pfi=c.pfi) ORDER BY pfi LIMIT 1`,
    )
    .get();
  await page.type(
    "#suburb-address",
    outer.title.replace(" MOOROOLBARK 3138", ""),
  );
  await Promise.all([
    page.waitForNavigation({ waitUntil: "domcontentloaded" }),
    toggle("Search"),
  ]);
  await page.waitForSelector(selected + " h2");
  assert.equal(
    (await page.$eval(selected + " h2", (n) => n.textContent)).toUpperCase(),
    outer.title.replace(" MOOROOLBARK 3138", ""),
  );
  assert.equal(await page.$("a.mb-local"), null);
  const school = db
    .prepare(
      `SELECT c.pfi,count(*) n FROM coverage c JOIN site_building b ON b.surface=c.surface
    WHERE c.active AND c.numbered AND c.zone_context='education' GROUP BY c.pfi ORDER BY n DESC LIMIT 1`,
    )
    .get();
  assert(school.n > 1);
  await go("/mooroolbark/map");
  await page.waitForSelector(".mb-filters select");
  await page.select(".mb-filters label:nth-child(2) select", "education");
  await page.waitForFunction(
    () => document.querySelector(".mb-filters p").textContent === "6 addresses",
  );
  assert.equal(
    await page.$$eval(".mb-map-layout aside li a", (nodes) => nodes.length),
    6,
  );
  const { lon, lat } = db
    .prepare("SELECT lon,lat FROM coverage WHERE pfi=?")
    .get(school.pfi);
  const boundary = JSON.parse(
    db.prepare("SELECT payload FROM metadata WHERE name='boundary'").get()
      .payload,
  );
  const points = boundary.coordinates.flat(
      boundary.type === "MultiPolygon" ? 2 : 1,
    ),
    xs = points.map((p) => p[0]),
    ys = points.map((p) => p[1]);
  const west = Math.min(...xs),
    east = Math.max(...xs),
    north = Math.max(...ys),
    south = Math.min(...ys);
  const ratio = Math.cos(((north + south) * Math.PI) / 360),
    scale = Math.min(680 / ((east - west) * ratio), 530 / (north - south));
  const box = await (await page.$(".mb-map-layout canvas")).boundingBox();
  await page.mouse.click(
    box.x +
      (box.width * ((lon - (west + east) / 2) * scale * ratio + 360)) / 720,
    box.y + (box.height * (((north + south) / 2 - lat) * scale + 285)) / 570,
  );
  await page.waitForFunction(
    () => document.querySelectorAll(".mb-map-layout aside li a").length === 1,
  );
  assert.equal(
    await page.$eval(".mb-map-layout aside li a", (a) =>
      a.getAttribute("href"),
    ),
    "/mooroolbark?pfi=" + school.pfi,
  );
  await go("/mooroolbark?pfi=" + school.pfi);
  await page.click(".mb-buildings summary");
  assert.equal(
    await page.$$eval(".mb-buildings a[href*='object=']", (a) => a.length),
    school.n,
  );
  const shop = db
    .prepare(
      `SELECT c.pfi FROM coverage c JOIN shared_roof r ON c.surface=r.surface WHERE c.active AND c.numbered
    AND c.zone_context='commercial' AND r.relation='commercial_row' AND c.address_result='site_only' ORDER BY c.pfi LIMIT 1`,
    )
    .get();
  assert(shop);
  await go("/mooroolbark?pfi=" + shop.pfi);
  assert.match(
    await page.$eval(selected, (n) => n.textContent),
    /separately bounded commercial properties/,
  );
  const candidate = db
    .prepare(
      "SELECT pfi,roof_evidence,partial_cover FROM coverage WHERE active AND numbered AND cover_proposal ORDER BY pfi LIMIT 1",
    )
    .get();
  assert(candidate && !candidate.roof_evidence && !candidate.partial_cover);
  await go("/mooroolbark?pfi=" + candidate.pfi);
  const proposal = await page.waitForSelector(
    "button::-p-text(Review proposal)",
  );
  assert.equal(
    await proposal.evaluate((el) => el.getAttribute("aria-pressed")),
    "false",
  );
  await proposal.click();
  assert.equal(
    await proposal.evaluate((el) => el.getAttribute("aria-pressed")),
    "true",
  );
  await go("/mooroolbark?pfi=202806254");
  const sharedUnits = await page.waitForSelector("summary::-p-text(Proposed shared roof)");
  await sharedUnits.click();
  const neighbours = await page.$$eval("details[open] li a", (elements) =>
    elements.map((el) => ({ title: el.textContent.toUpperCase(), url: el.getAttribute("href") })),
  );
  assert.equal(neighbours.length, 6);
  assert(neighbours.some((r) => r.title.includes("2/61 BRICE")));
  assert(neighbours.some((r) => r.title.includes("5/61 BRICE")));
  await toggle("Other premises under this roof");
  assert.equal(await page.$$eval("svg path title", (nodes) => nodes.length), 6);
  if (existsSync("data/property-register/mooroolbark/commercial-fieldwork.json")) {
    const review = new URL(await page.$eval("a[href*='fieldwork-annotations']", (el) => el.href));
    assert.equal(review.origin, "https://fieldwork-annotations.ben-ebsworth.workers.dev");
    assert.equal(review.searchParams.get("project"), "mooroolbark-review");
    if (existsSync("data/property-register/mooroolbark/commercial-corrections/202806254.json")) {
      assert.match(review.searchParams.get("item"), /^commercial-correction-202806254-/);
      await page.waitForSelector('path[data-layer="corrected"]');
      await toggle("Earlier Fieldwork outline");
      await page.waitForSelector('path[data-layer="earlierReview"]');
      await toggle("Revised shop roof");
      assert.equal(await page.$('path[data-layer="corrected"]'), null);
      const detail = await page.$('image[data-layer="detailPhoto"]');
      const indexed = JSON.parse(readFileSync("data/property-register/mooroolbark/commercial-corrections/202806254.json", "utf8"));
      assert.equal(Boolean(detail), Boolean(indexed.photo));
      if (indexed.photo) {
        const loaded = await detail.evaluate(async node => {
          const image = new Image();
          image.src = node.getAttribute("href");
          await image.decode();
          return image.naturalWidth / Number(node.getAttribute("width"));
        });
        assert.ok(loaded > 1, "Registered crop should have finer source pixels");
        await toggle("Google aerial");
        assert.equal(await page.$('image[data-layer="detailPhoto"]'), null);
      }
    } else {
      assert.match(review.searchParams.get("item"), /^commercial-roof-202806254-/);
    }
  }
  for (const pfi of [202806278, 202806286]) {
    await go("/mooroolbark?pfi=" + pfi);
    const sharedPath = 'svg path[data-layer="sharedAerial"]';
    await page.waitForSelector(sharedPath);
    await toggle("Whole shared roof detection");
    assert.equal(await page.$(sharedPath), null);
    if (existsSync("data/property-register/mooroolbark/commercial-frontage-fieldwork.json")) {
      const clip = await page.$eval('svg g[data-layer="propertyAerial"]', (g) => {
        const id = g.getAttribute("clip-path").slice(5, -1);
        return document.getElementById(id)?.querySelector("path")?.getAttribute("d");
      });
      assert.equal(clip, await page.$eval('svg path[data-layer="property"]', p => p.getAttribute("d")));
      await page.waitForSelector('svg path[data-layer="priorPortion"]');
      const review = new URL(await page.$eval("a[href*='fieldwork-annotations']", el => el.href));
      assert.match(review.searchParams.get("item"), new RegExp(`^commercial-frontage-${pfi}-[a-f0-9]{12}$`));
      await toggle("Aerial roof over this property");
      assert.equal(await page.$('svg g[data-layer="propertyAerial"]'), null);
    }
  }
  const proposed = db
    .prepare("SELECT pfi FROM official WHERE NOT active ORDER BY pfi LIMIT 1")
    .get();
  await go("/mooroolbark?pfi=" + proposed.pfi);
  assert.equal(
    await page.$eval(".mb-status", (n) => n.textContent),
    "Proposed address",
  );
  assert.equal(await page.$(selected + " svg"), null);
  await go("/mooroolbark?q=ZZ-UNKNOWN-ROAD");
  assert.equal(
    await page.$eval(selected + " [role=status]", (n) => n.textContent),
    "No matching addresses.",
  );
  await go("/mooroolbark?pfi=0");
  assert.match(
    await page.$eval(selected + " [role=status]", (n) => n.textContent),
    /identifier/,
  );
  await go("/mooroolbark?page=999999");
  assert.equal(
    await page.$$eval("nav.mb-pager a", (nodes) =>
      nodes.map((n) => n.textContent).join(" "),
    ),
    "Previous",
  );
  await page.setViewport({ width: 390, height: 844 });
  await go("/mooroolbark");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  );
  const mapping = (
    await (await fetch(base + "/api/address" + crmLink.slice(1))).json()
  ).mapping;
  assert.equal(mapping.district.pfi, 50999467);
  assert(
    mapping.outlines.features.some((f) => f.properties.role === "aerial_roof"),
  );
  await go(crmLink);
  await page.waitForSelector(
    '[aria-label="Property mapping"] a[href="/mooroolbark?pfi=50999467"]',
    { timeout: 35000 },
  );
  assert.deepEqual(errors, []);
  console.log(
    "Verified suburb totals, the Cambridge roof, shared shop and unit links, neighbouring roof portions, Fieldwork navigation, search, mobile layout and the main-map link.",
  );
} finally {
  db.close();
  await browser.close();
}
