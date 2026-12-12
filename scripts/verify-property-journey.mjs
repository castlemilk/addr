// Browser regression for the public property journey. Uses the local read-only
// property register and tiles. No CRM, scene, training or annotation writes.
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 90000;
const output = process.env.SHOT_DIR || path.join(tmpdir(), "addr-journey");
mkdirSync(output, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
  protocolTimeout: Math.max(timeout, 180000),
  args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const page = await browser.newPage();
page.setDefaultTimeout(timeout);
const errors = [];
page.on("pageerror", error => errors.push(error.message));
const shot = name => page.screenshot({ path: path.join(output, `${name}.png`) });
const wait = selector => page.waitForSelector(selector, { visible: true });
const click = async selector => { await wait(selector); await page.click(selector); };
const search = 'input[role="combobox"]';
const studio = 'dialog.studio[open]';
const waitForMap = () => page.waitForFunction(() => {
  const map = window.__addrMap;
  return map?.isStyleLoaded() && !!map.getLayer("selected-property-lines") && !map.isMoving();
});
const activeId = async () => new URL(page.url()).searchParams.get("address");
const addressText = async () => page.$eval('[aria-label="Selected address"] h1', el => el.title || el.textContent);
const button = label => `button[aria-label="${label}"]`;

// Inspect the actual PNG offered by the snapshot button without writing a download.
async function snapshot() {
  const result = await page.evaluate(async () => {
    const anchor = HTMLAnchorElement.prototype;
    const original = anchor.click;
    let href, name;
    try {
      anchor.click = function () { href = this.href; name = this.download; };
      document.querySelector(".studio-download").click();
    } finally {
      anchor.click = original;
    }
    const png = await fetch(href).then(r => r.blob());
    const pixels = await createImageBitmap(png);
    const hash = await crypto.subtle.digest("SHA-256", await png.arrayBuffer());
    const size = [pixels.width, pixels.height];
    pixels.close();
    return { name, type: png.type, size, hash: Array.from(new Uint8Array(hash)) };
  });
  assert.match(result.name, /^addr-model-\d+\.png$/);
  assert.equal(result.type, "image/png");
  assert(result.size.every(n => n > 300));
  return result.hash;
}

// Capture the actual download, including its binary vertex buffers. Nothing
// is written to the browser's download folder.
async function modelFile() {
  const result = await page.evaluate(async () => {
    const anchor = HTMLAnchorElement.prototype;
    const original = anchor.click;
    let timer;
    try {
      const { url, name } = await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error("No model download")), 60000);
        anchor.click = function () { resolve({url:this.href,name:this.download}); };
        document.querySelector(".studio-glb").click();
      });
      const blob = await fetch(url).then(response => response.blob());
      const data = await blob.arrayBuffer(), view = new DataView(data);
      const header = [0,4,8,12,16].map(offset => view.getUint32(offset,true));
      const json = JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,header[3])));
      const start = 28 + header[3];
      let low = Infinity, high = -Infinity;
      for (const mesh of json.meshes) {
        const pos = json.accessors[mesh.primitives[0].attributes.POSITION];
        const buffer = json.bufferViews[pos.bufferView];
        const xyz = new Float32Array(data,start+(buffer.byteOffset || 0)+(pos.byteOffset || 0),3*pos.count);
        for (let i = 1; i < xyz.length; i+=3) {
          low = Math.min(low,xyz[i]);
          high = Math.max(high,xyz[i]);
        }
      }
      return { name, type:blob.type, size:blob.size, header, low, high, textures:json.images?.length ?? 0,
        meta:json.nodes.find(n => n.extras?.source).extras, materials:json.materials.map(m => m.name) };
    } finally {
      clearTimeout(timer);
      anchor.click = original;
    }
  });
  assert.match(result.name,/^addr-.*\.glb$/);
  assert.equal(result.type,"model/gltf-binary");
  assert.deepEqual(result.header.slice(0,3),[0x46546c67,2,result.size]);
  assert.equal(result.header[4],0x4e4f534a);
  assert.deepEqual(result.materials.sort(),["Base","Roof","Walls"]);
  assert.equal(result.textures,0);
  assert.equal(result.low,0,"no underground terrain skirt");
  assert(Math.abs(result.high - result.meta.peakM) < .001);
  assert.equal(result.meta.units,"metres");
  return result.meta;
}

async function inspectOutline(role) {
  // Use an interior point actually visible at this bearing, outside all map controls.
  const point = await page.evaluate(role => {
    const map = window.__addrMap;
    const bounds = map.getCanvas().getBoundingClientRect();
    for (const feature of map.queryRenderedFeatures({ layers: ["selected-property-fill"] })) {
      if (feature.properties.role !== role || feature.geometry.type !== "Polygon") continue;
      const points = feature.geometry.coordinates[0].map(coords => map.project(coords));
      const xs = points.map(p => p.x), ys = points.map(p => p.y);
      // Pointer coordinates are rounded to CSS pixels. Query the same point
      // that the browser will dispatch and stay clear of competing edges.
      for (let cy = Math.ceil(bounds.top + Math.min(...ys)); cy < bounds.top + Math.max(...ys); cy += 5) {
        for (let cx = Math.ceil(bounds.left + Math.min(...xs)); cx < bounds.left + Math.max(...xs); cx += 5) {
          if (!document.elementFromPoint(cx, cy)?.matches(".maplibregl-canvas")) continue;
          const x = cx - bounds.left, y = cy - bounds.top;
          const hits = map.queryRenderedFeatures([x, y], { layers: ["selected-property-fill", "selected-property-lines"] });
          if (!hits.length || hits[0].properties.role !== role || (role !== "canopy" && hits.some(f => f.properties.role === "canopy"))) continue;
          if (map.queryRenderedFeatures([[x - 1, y - 1], [x + 1, y + 1]], { layers: ["selected-property-lines"] }).length) continue;
          return { x: cx, y: cy };
        }
      }
    }
    return null;
  }, role);
  assert(point, `visible ${role} outline`);
  await page.mouse.click(point.x, point.y);
  await wait(".map-feature-info");
  const title = await page.$eval(".map-feature-info strong", el => el.innerText);
  assert.equal(title, role === "canopy" ? "Tree crown" : "Aerial roof outline");
  assert.equal(await activeId(), "29790", "inspecting an outline preserves the address");
}

// A selected roof can be stored in a scan filed under a different address.
// Follow only an existing link. Never start analysis or write a review.
async function verifySceneReturn() {
  const response = await fetch(`${base}/api/scenes/house?address_id=29790`);
  assert.ok(response.ok, "saved scene lookup");
  const { scene } = await response.json();
  if (!scene) return;
  const target = new URL(scene.review_url, base);
  assert.equal(target.searchParams.get("address"), "29790");
  await page.waitForFunction(href => document.querySelector("a.analysis-action")?.href === href, {}, target.href);
  // A complete map teardown can skip the custom layer removal hook. An
  // outstanding animation frame would then read from a destroyed map style.
  await page.waitForFunction(() => window.__addrMap.getLayer("real-roof-3d")?.implementation);
  await page.evaluate(() => {
    const layer = window.__addrMap.getLayer("real-roof-3d").implementation;
    const release = layer.onRemove.bind(layer);
    layer.onRemove = (...args) => {
      release(...args);
      window.testRoofReleased = true;
    };
  });
  await click("a.analysis-action");
  await wait(".property-review .scene-svg image");
  assert.equal(await page.evaluate(() => window.testRoofReleased), true, "leaving for review releases the 3D map renderer");
  assert.equal(await activeId(), "29790");
  if (target.searchParams.has("object")) {
    assert.equal(new URL(page.url()).searchParams.get("object"), target.searchParams.get("object"));
  }
  const visible = await page.$eval(".scene-image-scroll", el => {
    const bounds = el.getBoundingClientRect();
    return Math.min(innerHeight, bounds.bottom) - Math.max(0, bounds.top);
  });
  assert(visible >= 320, "aerial is in view on arrival");
  await click(".scene-filter-toggle");
  await wait(".scene-queue-controls");
  await click(".scene-filter-toggle");
  await page.waitForSelector(".scene-queue-controls", { hidden: true });
  const previousSize = page.viewport();
  await page.setViewport({ width: 320, height: 568 });
  await click(button("Jump to review"));
  assert.equal(await page.$eval("#scene-review-card", el => el === document.activeElement), true);
  assert.equal(await page.$eval(".scene-image-scroll", el => {
    const bounds = el.getBoundingClientRect();
    return bounds.top >= 0 && bounds.bottom <= innerHeight && document.documentElement.scrollWidth <= innerWidth;
  }), true, "small phones can jump to the full aerial without horizontal scrolling");
  await click(".scene-mobile-tools");
  await wait(".scene-edit-tools .review-button");
  await click(".scene-mobile-tools");
  await page.setViewport(previousSize);
  await click('[aria-label="Scene view"] button:last-child');
  await wait(".scene-3d-canvas canvas");
  await click('nav[aria-label="Workspaces"] a[href^="/map?"]');
  await wait(".property-estimates");
  assert.equal(await activeId(), "29790", "Map returns to the requested address, including on shared scans");
  assert.match(await addressText(), /27 CAMBRIDGE ROAD/);
}

try {
  await page.setViewport({ width: 1440, height: 900 });
  await page.goto(base, { waitUntil: "networkidle2" });
  await wait(search);
  assert.equal(await page.$$(".maplibregl-canvas").then(nodes => nodes.length), 0, "no map on the landing page");
  await shot("landing");
  await click('a[data-layer="trees"]');
  const picker = '#layers [aria-controls="layer-inspection"]';
  await page.waitForFunction(() => document.querySelector('#layers [aria-pressed="true"]')?.textContent === "Trees");
  await click('button[aria-label="Show example overlay"]');
  assert.equal(await page.$("#layer-inspection figure > svg"), null);
  const layers = await page.$$(picker);
  assert.equal(layers.length, 6);
  for (const layer of layers) {
    await layer.click();
    await page.waitForFunction(el => el.ariaPressed === "true", {}, layer);
    assert(await page.$("#layer-inspection figure > svg"), "changing layers reveals the overlay");
  }
  assert.match(await page.$eval("#layer-inspection", el => el.innerText), /no flood assessment/i);
  await shot("layers");
  await page.select("#layer-inspection select", "buildings");
  await wait("#layer-inspection [data-overlay=buildings]");
  assert.equal(await page.$$eval("#layer-inspection [data-overlay]", nodes => nodes.length), 2);
  await click('button[aria-label="Show example overlay"]');
  assert.equal(await page.$("#layer-inspection [data-overlay=flood]"), null);
  assert(await page.$("#layer-inspection [data-overlay=buildings]"));
  await layers[1].click();
  assert.equal(await page.$eval("#layer-inspection select", el => el.value), "flood");
  assert.match(await page.$eval("#layer-inspection figcaption", el => el.innerText), /no flood assessment/i);
  await page.select("#layer-inspection select", "");
  assert.equal(await page.$$eval("#layer-inspection [data-overlay]", nodes => nodes.length), 1);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
  await page.type(search, "27 Cambridge Road");
  await wait('[role="option"]');
  await page.keyboard.press("ArrowDown");
  await page.waitForFunction(() => document.querySelector('[role="option"][aria-selected="true"]')?.textContent.includes("27 CAMBRIDGE ROAD"));
  await page.keyboard.press("Escape");
  await page.waitForSelector('[role="listbox"]', { hidden: true });
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await wait(".property-estimates");
  await waitForMap();
  assert.match(await addressText(), /27 CAMBRIDGE ROAD/);
  assert.equal(await activeId(), "29790");
  assert(new URL(page.url()).searchParams.has("addressUuid"), "stable address identifier");
  assert(!new URL(page.url()).searchParams.has("addressName"), "transient name was verified");
  assert.equal(await page.$$eval(".property-legend button[aria-pressed=true]", els => els.length), 4);
  await page.waitForFunction(() => window.__addrMap.getLayer("real-roof-3d")?.implementation?.selected?.surface);
  const roof = await page.evaluate(() => {
    const selected = window.__addrMap.getLayer("real-roof-3d").implementation.selected;
    return { source: selected.source, address: selected.address.id, area: selected.aerial?.building.areaM2,
      plan: selected.surface.measurements.plan, surface: selected.surface.measurements.surface };
  });
  assert.equal(roof.address, 29790);
  assert.equal(roof.source, "Saved correction", "opening an address preserves a saved correction");
  const estimates = await page.$eval(".property-estimates", el => el.innerText);
  assert(estimates.includes(roof.plan.toFixed(1) + " m²") && estimates.includes(roof.surface.toFixed(1) + " m²"));
  await shot("property");
  // Simulate both outcomes without reading or changing the system clipboard.
  await page.evaluate(() => {
    history.replaceState(null, "", location.href + "&unrelated=test");
    Object.defineProperty(navigator, "clipboard", {
      configurable: true, value: { writeText: async () => { throw new Error("Permission denied"); } },
    });
  });
  await click(button("Copy property link"));
  await wait(".copy-manual input");
  const copyLink = new URL(await page.$eval(".copy-manual input", input => input.value));
  assert.equal(copyLink.pathname, "/map");
  assert.equal(copyLink.searchParams.has("unrelated"), false);
  assert.equal(copyLink.searchParams.get("addressUuid"), new URL(page.url()).searchParams.get("addressUuid"));
  assert.equal(copyLink.searchParams.get("address"), "29790");
  await click(button("Dismiss copy field"));
  await page.evaluate(() => { navigator.clipboard.writeText = async text => { window.testCopiedLink = text; }; });
  await click(button("Copy property link"));
  assert.equal(await page.evaluate(() => window.testCopiedLink), copyLink.href);
  assert.equal(await page.$(".copy-manual"), null);

  await click(button("Switch to 2D"));
  await page.waitForFunction(() => window.__addrMap.getPitch() === 0 && !window.__addrMap.isMoving());
  await waitForMap();
  const trees = ".property-legend button:last-child";
  await click(trees);
  await page.waitForFunction(async () => !(await window.__addrMap.getSource("selected-property-evidence").getData()).features.some(f => f.properties.role === "canopy"));
  await click(trees);
  await page.waitForFunction(() => window.__addrMap.queryRenderedFeatures({ layers: ["selected-property-fill"] }).some(f => f.properties.role === "canopy"));
  await inspectOutline("canopy");
  assert.match(await page.$eval(".map-feature-info", el => el.innerText), /Tree crown.*m².*overlaps the lot.*Inspect the tree scan/s);
  await shot("canopy");
  await click(".map-feature-info button");
  await wait(studio + " .studio-metrics");
  await wait('.studio-view[aria-busy="false"]');
  const crownToggle = '::-p-aria(Tree crown outlines[role="checkbox"])';
  assert.equal(await page.$eval(crownToggle, node => node.checked), true, "a crown opens the registered tree outlines in Studio");
  await click(".studio-camera " + button("Top view"));
  const canopySnapshot = await snapshot();
  await shot("crowns");
  await click(crownToggle);
  assert.notDeepEqual(await snapshot(), canopySnapshot, "hiding crown polygons changes the rendered site");
  await page.keyboard.press("Escape");
  await page.waitForSelector(studio, { hidden: true });
  await waitForMap();
  await inspectOutline("aerial_roof");
  await click(".map-feature-info button");
  await wait(studio + " .studio-metrics");
  await wait('.studio-view[aria-busy="false"]');
  assert.equal(new URL(page.url()).searchParams.get("studio"), "1");
  const original = await page.$eval(".studio-metrics", el => el.innerText);
  const outline = '.studio-select select[aria-label="Roof outline"]';
  assert.equal(await page.$eval(outline, el => el.value), "aerial", "the aerial selection opens its own model");
  assert(original.includes(roof.area.toFixed(1) + " m²"));
  const downloaded = await modelFile();
  assert.equal(downloaded.source, "Aerial outline");
  assert(downloaded.defaultEaves && !downloaded.preview);
  assert(Math.abs(downloaded.footprintM2 - roof.area) < .001);
  await wait(".studio-source-link");
  await wait(".studio-controls label input[type=checkbox]:enabled");
  const project = '::-p-aria(Project photo onto roof[role="checkbox"])';
  assert(await page.$eval(project, input => input.checked && !input.disabled), "source photograph is available");
  const textured = await snapshot();
  await click(project);
  assert.notDeepEqual(await snapshot(), textured, "projecting the photo changes the roof");
  await click(project);
  await click(".studio-switch button:nth-child(2)");
  await wait(".studio-trace");
  const traced = await snapshot();
  await shot("aerial-check");
  await click(".studio-compare input");
  await wait(".studio-key .studio-other");
  await wait(".studio-difference");
  assert.notDeepEqual(await snapshot(), traced, "a second registered outline is drawn on the same photo");
  await shot("compare");
  await click(".studio-compare input");
  assert.deepEqual(await snapshot(), traced, "the original drawing stays in place");
  await click(".studio-trace");
  assert.notDeepEqual(await snapshot(), traced, "hide lines exposes the clean photograph");
  await click(".studio-trace");
  await click(".studio-camera " + button("Zoom in"));
  assert.notDeepEqual(await snapshot(), traced);
  await click(".studio-camera " + button("Reset photo"));
  assert.deepEqual(await snapshot(), traced, "plan reset restores its projection");
  await page.select(outline, "correction");
  await wait('.studio-view[aria-busy="false"]');
  assert((await page.$eval(".studio-metrics", el => el.innerText)).includes(roof.plan.toFixed(1) + " m²"));
  const correction = await modelFile();
  assert.equal(correction.source, "Saved correction");
  assert(!correction.defaultEaves && !correction.preview);
  assert(Math.abs(correction.slopedAreaM2 - roof.surface) < .001);
  await shot("saved-check");
  await page.select(outline, "aerial");
  await wait('.studio-view[aria-busy="false"]');
  await click(".studio-switch button:first-child");
  assert.equal(await page.$eval(".studio-metrics", el => el.innerText), original);
  assert.equal(await page.$eval(crownToggle, node => node.checked), false);
  await shot("studio");
  await click(".studio-modes button:nth-child(2)");
  await click(".studio-lighting summary");
  const initialLight = await snapshot();
  await page.focus('input[aria-label="Sun elevation"]');
  await page.keyboard.press("Home");
  await page.focus('input[aria-label="Sun direction"]');
  await page.keyboard.press("Home");
  const lowSun = await snapshot();
  assert.notDeepEqual(lowSun, initialLight, "the lighting control changes the model");
  await page.$eval(".studio-lighting", el => el.scrollIntoView({ block: "center" }));
  await shot("shadows");
  await click('.studio-lighting input[type="checkbox"]');
  assert.notDeepEqual(await snapshot(), lowSun, "switching the shadow off changes the ground");
  await click(".studio-lighting button");
  assert.deepEqual(await snapshot(), initialLight, "reset produces the same lighting");
  await click(".studio-lighting summary");
  await click(".studio-modes button:first-child");
  for (const name of ["Rotate right", "Zoom in", "Top view", "Reset camera", "Auto-orbit", "Auto-orbit"]) {
    await click(".studio-camera " + button(name));
  }
  await click(".studio-preview summary");
  await page.select(".studio-preview select", "flat");
  await page.waitForFunction(() => document.querySelector(".studio-metrics").innerText.includes("Flat"));
  const flat = await modelFile();
  assert(flat.preview && flat.source === downloaded.source);
  assert(Math.abs(flat.slopedAreaM2 - downloaded.footprintM2) < .001);
  await click(".studio-preview button");
  assert.equal(await page.$eval(".studio-metrics", el => el.innerText), original, "restore returns to the extracted model");
  await page.keyboard.press("Escape");
  await page.waitForSelector(studio, { hidden: true });
  assert.equal(await activeId(), "29790");
  assert(!new URL(page.url()).searchParams.has("studio"));
  await click(".property-check");
  await wait(".studio-trace");
  assert.equal(new URL(page.url()).searchParams.get("studio"), "photo");
  assert.equal(await page.$eval(outline, el => el.value), "aerial");
  await click(".studio-close");
  await page.waitForSelector(studio, { hidden: true });
  await click(button("Switch to 3D"));
  await page.waitForFunction(() => window.__addrMap.getPitch() > 30 && !window.__addrMap.isMoving());
  await waitForMap();
  assert(await page.evaluate(() => !!window.__addrMap.getLayer("real-roof-3d")), "3D roof layer returns after a style change");
  await click(button("Switch to dark map"));
  await waitForMap();
  await shot("dark");

  const camera = () => page.evaluate(() => [window.__addrMap.getPitch(), window.__addrMap.getBearing()]);
  const beforeCapture = await camera();
  await click(".map-review");
  await wait(".map-edit-toolbar");
  await page.waitForFunction(() => window.__addrMap.getPitch() === 0 && window.__addrMap.isStyleLoaded());
  const tiny = await page.$eval(".maplibregl-canvas", node => {
    const box = node.getBoundingClientRect();
    return [box.x + box.width / 2, box.y + box.height / 2];
  });
  await page.mouse.move(...tiny);
  await page.mouse.down();
  await page.mouse.move(tiny[0] + 8, tiny[1] + 12);
  await page.mouse.up();
  await wait('.map-edit-toolbar [role="alert"]');
  await page.keyboard.press("Escape");
  await waitForMap();
  assert.deepEqual(await camera(), beforeCapture, "cancel restores the user's camera");
  assert.equal(await page.$eval(".map-layer-menu select", el => el.value), "dark");
  await verifySceneReturn();

  await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
  await page.goto(`${base}/?address=29790`, { waitUntil: "networkidle2" });
  await waitForMap();
  assert.equal(new URL(page.url()).pathname, "/map", "legacy property links redirect");
  await page.tap(button("Switch workspace"));
  await wait(".workbench-nav");
  await page.keyboard.press("Escape");
  await page.waitForSelector(".workbench-nav", { hidden: true });
  await shot("phone-map");
  await page.tap(".address-handle");
  await wait(".property-estimates");
  await shot("phone-estimates");
  await page.tap(".address-handle");
  await page.tap(button("Open 3D Studio"));
  await wait(".studio-handle");
  await page.tap(".studio-handle");
  await wait(".studio-controls .studio-metrics");
  await shot("phone-studio");
  await page.tap(".studio-close");
  await page.waitForSelector(studio, { hidden: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, "no horizontal page scroll on phone");
  await page.tap(".map-review");
  await wait(".map-edit-toolbar");
  await page.waitForFunction(() => window.__addrMap.getPitch() === 0 && window.__addrMap.isStyleLoaded());
  const [x, y] = await page.$eval(".maplibregl-canvas", node => {
    const bounds = node.getBoundingClientRect();
    return [bounds.x + bounds.width / 2, bounds.y + bounds.height / 2];
  });
  await page.touchscreen.touchStart(x - 60, y - 60);
  await page.touchscreen.touchMove(x + 60, y + 60);
  await page.touchscreen.touchEnd();
  await page.waitForFunction(() => location.pathname === "/scenes/new" && new URLSearchParams(location.search).has("bounds"));
  const bounds = new URL(page.url()).searchParams.get("bounds").split(",").map(Number);
  assert(bounds[0] < bounds[2] && bounds[1] < bounds[3], "touch drag proposes a valid rectangle");
  await page.goto(`${base}/map?address=29790&addressName=Wrong&studio=1`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.querySelector(".address-handle")?.textContent.includes("differs from the local register"));
  assert.equal(await page.$(studio), null, "a mismatched address cannot open another property's model");
  assert.equal(await page.$(".property-estimates"), null);
  assert.equal(await page.$eval(".address-inspect", el => el.disabled), true);
  await page.goto(`${base}/map?lat=&lon=145&studio=1`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.querySelector(".address-handle")?.textContent.includes("invalid map coordinates"));
  assert.equal(await page.$(studio), null);
  assert.equal(await page.$(".property-estimates"), null);
  await page.goto(`${base}/map?address=29790&studio=photo`, { waitUntil: "domcontentloaded" });
  await wait(".studio-trace");
  await wait('.studio-view[aria-busy="false"]');
  await page.tap(".studio-handle");
  assert.equal(await page.$eval(outline, el => el.value), "aerial", "the photo deep link opens the exact aerial drawing");
  await page.tap(".studio-compare input");
  await wait(".studio-difference");
  await page.tap(".studio-handle");
  await wait(".studio-key .studio-other");
  await shot("phone-compare");
  assert.deepEqual(errors, []);
  console.log("Verified landing, layer comparisons, keyboard search, four map layers, tree and roof inspection, 3D crowns, shadows, snapshots, GLB downloads, preview, dark theme, linked scene navigation and touch selection.");
} catch (error) {
  await shot("failure").catch(() => {});
  console.error("Journey stopped at", page.url(), errors, error);
  throw error;
} finally {
  await browser.close();
}
