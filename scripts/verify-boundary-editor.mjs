// Synthetic Connect responses exercise editing, save failures and retries without CRM access.
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const output = process.env.SHOT_DIR || path.join(tmpdir(), "addr-boundaries");
mkdirSync(output, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true, args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const page = await browser.newPage();
page.setDefaultTimeout(90000);
const shot = name => page.screenshot({ path: path.join(output, `${name}.png`) });
const wait = selector => page.waitForSelector(selector, { visible: true });
const action = label => `button[aria-label="${label}"]`;
const key = name => page.keyboard.press(name);
const visibleEditor = ".boundary-tools";
const vertex = index => `[data-crm-vertex="${index}"]`;
const opening = 'button[title="Edit boundary vertices"]';
const ring = (x,y,size) => [[x,y],[x+size,y],[x+size,y+size],[x,y+size],[x,y]].map(([dx,dy]) =>
  [145.31252 + dx / 88000, -37.79044 + dy / 111320]);
const original = { type: "MultiPolygon", coordinates: [[ring(-15,-9,18),ring(-11,-5,6).reverse()], [ring(5,0,8)]] };
const feature = { id: "75", addressId: "29790", kind: "FEATURE_KIND_OBJECT", label: "Test building",
  geometryJson: JSON.stringify(original), properties: { source: "fixture" } };
const submitted = [], errors = [];
let delaySave;
await page.setRequestInterception(true);
page.on("pageerror", error => errors.push(error.message));
page.on("request", async request => {
  const url = new URL(request.url());
  if (!url.pathname.includes("/crm.v1.CrmService/")) {
    if (!["GET", "HEAD", "OPTIONS"].includes(request.method()) && !url.pathname.includes("/geo.v1.")) {
      return request.abort();
    }
    return request.continue();
  }
  const headers = { "access-control-allow-origin": "*", "access-control-allow-methods": "POST,OPTIONS,GET",
    "access-control-allow-headers": "*", "content-type": "application/json" };
  const respond = (value, status = 200) => request.respond({ status, headers, body: JSON.stringify(value) });
  if (request.method() === "OPTIONS") return respond({});
  switch (url.pathname.split("/").at(-1)) {
    case "WhoAmI": return respond({ principal: "Reviewer", keyLabel: "local-noauth", roles: ["editor"], scopes: ["crm.read", "crm.object.write"] });
    case "GetAddressCrm": return respond({ features: [feature], meta: { addressId: "29790" } });
    case "UpsertFeature":
      submitted.push(JSON.parse(request.postData()));
      if (submitted.length === 1 || submitted.length === 3) return respond({ code: "unavailable", message: "Simulated outage" }, 503);
      if (submitted.length > 3) return respond({ feature: { ...submitted.at(-1), id: "76" } });
      await new Promise(resolve => { delaySave = resolve; });
      feature.geometryJson = submitted.at(-1).geometryJson;
      return respond({ feature });
    default: return request.abort();
  }
});

async function open() {
  await wait(opening);
  await page.click(opening);
  await wait(visibleEditor);
  await wait(vertex(0));
  await page.waitForFunction(() => {
    const map = window.__addrMap;
    return map?.getPitch() === 0 && !map.isMoving();
  });
}
const count = () => page.$$eval("[data-crm-vertex]", nodes => nodes.length);
const location = index => page.$eval(vertex(index), el => [el.style.left, el.style.top]);
try {
  await page.setViewport({ width: 1400, height: 900 });
  await page.goto(`${base}/map?address=29790&crm=1`, { waitUntil: "networkidle2" });
  await wait(opening);
  await shot("crm");
  await open();
  assert.equal(await count(), 4);
  await page.waitForFunction(async () => {
    const source = window.__addrMap.getSource("selected-property-evidence");
    return source && (await source.getData()).features.length === 0;
  });
  assert.equal(await page.$eval(action("Aerial background"), el => el.ariaPressed), "true");
  assert.equal(await page.$$eval(".boundary-tools select option", options => options.length), 3, "two parts and one gap");
  const initial = await location(0);
  await page.focus(vertex(0));
  await key("ArrowLeft");
  const edited = await location(0);
  assert.notDeepEqual(edited, initial);
  await page.click(action("Aerial background"));
  assert.deepEqual(await location(0), edited, "switching to a street background keeps the draft");
  await page.click(action("Undo boundary edit"));
  assert.deepEqual(await location(0), initial);
  await page.click(action("Redo boundary edit"));
  assert.deepEqual(await location(0), edited);
  await page.click(vertex(1));
  await page.click(action("Add point after selection"));
  assert.equal(await count(), 5);
  const centre = index => page.$eval(vertex(index), element => {
    const box = element.getBoundingClientRect();
    return [box.x + box.width / 2, box.y + box.height / 2];
  });
  const neighbour = await centre(1);
  await page.mouse.move(...await centre(2));
  await page.mouse.down();
  await page.mouse.move(neighbour[0] + 2, neighbour[1] - 8, { steps: 3 });
  await page.mouse.up();
  await page.mouse.click(...neighbour);
  assert.equal(await page.$eval(vertex(1), button => button === document.activeElement && button.ariaPressed === "true"), true,
    "overlapping handles select and focus the closest point");
  await page.click(action("Undo boundary edit"));
  await page.click(vertex(2));
  await page.click(action("Remove selected point"));
  assert.equal(await count(), 4);
  await page.select(".boundary-tools select", "1");
  const hole = await page.$eval(vertex(0), el => {
    const r = el.getBoundingClientRect();
    return [r.left + r.width / 2, r.top + r.height / 2];
  });
  await page.mouse.move(...hole);
  await page.mouse.down();
  await page.mouse.move(hole[0] + 10, hole[1] + 4, { steps: 4 });
  await page.mouse.up();
  await shot("edited");
  await page.click(".boundary-save");
  await wait(".boundary-tools [role=alert]");
  assert.match(await page.$eval(".boundary-tools [role=alert]", el => el.textContent), /draft is still here/);
  assert.equal(submitted.length, 1);
  const saved = JSON.parse(submitted[0].geometryJson);
  assert.equal(saved.type, "MultiPolygon");
  assert.deepEqual(saved.coordinates[1], original.coordinates[1]);
  for (let i = 0; i < 2; i++) {
    const changed = saved.coordinates[0][i];
    assert.equal(changed.length, 5);
    assert.deepEqual(changed[0], changed[4], "reclose the moved ring");
    assert.notDeepEqual(changed[0], original.coordinates[0][i][0]);
    assert.deepEqual(changed.slice(1,4), original.coordinates[0][i].slice(1,4));
  }
  assert.equal(submitted[0].id, feature.id);
  assert.equal(submitted[0].addressId, feature.addressId);
  assert.equal(submitted[0].label, feature.label);
  await shot("retry");
  await page.click(".boundary-save");
  await wait(".boundary-save:disabled");
  await key("Enter");
  await key("Escape");
  assert(await page.$(visibleEditor), "navigation is held while saving");
  assert.deepEqual(submitted, [submitted[0], submitted[0]], "retry sends the same draft exactly once");
  delaySave();
  await wait(opening);
  await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
  await page.goto(`${base}/map?address=29790&crm=1`, { waitUntil: "networkidle2" });
  await wait(opening);
  await page.tap(".crm-shortcuts button:nth-child(2)");
  await page.waitForFunction(() => document.activeElement?.id === "crm-boundaries");
  assert(await page.$eval(".crm-body", el => el.scrollWidth <= el.clientWidth), "CRM fits the phone width");
  assert(await page.$eval(".crm-header", el => el.getBoundingClientRect().top >= 0), "CRM header stays visible");
  await shot("phone-crm");
  await open();
  await page.tap(vertex(1));
  await page.tap(action("Add point after selection"));
  await shot("phone-edit");
  assert.equal(await count(), 5);
  await page.tap(action("Remove selected point"));
  await key("Escape");
  await wait('::-p-aria(Discard[role="button"])');
  await page.click('::-p-aria(Discard[role="button"])');
  await wait(opening);
  assert.equal(submitted.length, 2, "discard never saves");

  await page.tap(".crm-shortcuts button:nth-child(2)");
  await page.tap('::-p-aria(Draw object[role="button"])');
  await wait(".map-edit-toolbar");
  // Drawing is available as soon as the flat map is ready, even if a remote tile is outstanding.
  await page.waitForFunction(() => window.__addrMap?.getPitch() === 0 && window.__addrMap.getLayer("selected-property-lines"));
  const { x, y } = await page.$eval(".maplibregl-canvas", el => {
    const { left, top, width, height } = el.getBoundingClientRect();
    return { x: left + width / 2, y: top + height / 2 };
  });
  const draw = (dx, dy) => page.touchscreen.tap(x + dx, y + dy);
  await draw(-55, -55);
  await page.waitForFunction(() => document.querySelector(".map-edit-toolbar")?.innerText.includes("1 point"));
  await page.waitForFunction(async () => {
    const source = window.__addrMap.getSource("crm-draft");
    return source && (await source.getData()).features.some(f => f.geometry.type === "MultiPoint" && f.geometry.coordinates.length === 1);
  });
  await draw(55, 55);
  await draw(55, -55);
  await draw(-55, 55);
  await page.tap('::-p-aria(Finish[role="button"])');
  await wait(".map-edit-toolbar [role=alert]");
  assert.equal(submitted.length, 2, "crossed edges cannot be saved");
  await page.tap('::-p-aria(Undo point[role="button"])');
  await draw(-55, -55);
  await wait(".crm-drawing-error");
  assert.equal(submitted.length, 3);
  assert.equal(JSON.parse(submitted[2].geometryJson).coordinates[0].length, 4);
  await page.tap('::-p-aria(Retry drawing[role="button"])');
  await wait(opening);
  assert.equal(submitted.length, 4, "only a deliberate retry repeats the drawing");
  assert.deepEqual(submitted[3], submitted[2]);
  await key("Escape");
  await page.waitForSelector(".address-crm", { hidden: true });
  assert.deepEqual(errors, []);
  console.log("Verified multipart boundaries, gaps, undo, nudging, drag, retained drafts, retries, discard, touch drawing and crossing checks with simulated Connect responses.");
} catch (err) {
  await shot("failure").catch(() => {});
  console.error("Boundary test stopped", page.url(), errors);
  throw err;
} finally {
  delaySave?.();
  await browser.close();
}
