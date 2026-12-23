// Exercise the real browser editor against an in-memory project. No account or server connection is used.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { resolve, extname } from "node:path";
import puppeteer from "puppeteer-core";

const root = resolve("apps/annotation-web/dist");
const project = { id: "fixture", name: "Editing test", revision: 1, description: "Isolated test" };
const labels = [{ projectId: project.id, id: "park", name: "Park", color: "#147560", revision: 1 }];
const ring = [[.24, .22], [.72, .22], [.72, .7], [.24, .7], [.24, .22]];
let saved = {
  id: "photo", projectId: project.id, title: "Playing fields", adapter: "image", revision: 1,
  status: "unreviewed", tags: [], notes: "", metadata: {},
  source: { url: "/examples/fieldwork-scene.svg", width: 1200, height: 800 },
  annotations: [
    { id: "area", labelId: "park", geometry: { type: "Polygon", coordinates: [ring] } },
    { id: "entry", geometry: { type: "Point", coordinates: [.86, .4] } },
  ],
};
let failSave = false;
let submissions = 0;
const assets = new Map();
function asset(bytes, contentType) {
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const url = "/api/v1/assets/" + sha256;
  assets.set(url, { bytes, contentType });
  return { sha256, url, contentType, bytes: bytes.length };
}
const server = createServer(async (req, res) => {
  const path = new URL(req.url, "http://fixture.invalid").pathname;
  function json(status, value) { res.writeHead(status, { "Content-Type": "application/json" }); res.end(JSON.stringify(value)); }
  if (path === "/api/auth/config") return json(200, { enabled: false });
  if (assets.has(path)) {
    const { bytes, contentType } = assets.get(path);
    res.writeHead(200, { "Content-Type": contentType });
    return res.end(bytes);
  }
  if (path.startsWith("/annotation.v1.AnnotationService/")) {
    let body = "";
    for await (const chunk of req) body += chunk;
    const data = JSON.parse(body).data;
    const method = path.split("/").pop();
    if (method === "SaveItem") {
      submissions++;
      if (saved.id !== "photo" || failSave || data.expectedRevision !== saved.revision) return json(409, { code: "aborted", message: "Simulated revision conflict" });
      saved = { ...data.item, revision: saved.revision + 1 };
      return json(200, { data: { item: saved } });
    }
    const responses = {
      GetInfo: { adapters: [{ id: "image" }, { id: "map" }, { id: "addr-scene" }], workspace: { id: "legacy" } },
      ListProjects: { projects: [project] }, ListItems: { items: [saved] },
      ListLabels: { labels }, GetItem: { item: saved, labels },
    };
    if (!responses[method]) return json(404, {});
    return json(200, { data: responses[method] });
  }
  try {
    const file = resolve(root, "." + (path === "/" ? "/index.html" : path));
    if (!file.startsWith(root + "/")) return json(404, {});
    const bytes = await readFile(file);
    res.writeHead(200, { "Content-Type": ({ ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2" })[extname(file)] || "application/octet-stream" });
    res.end(bytes);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise(done => server.listen(0, "127.0.0.1", done));
const origin = "http://127.0.0.1:" + server.address().port;
let browser;
try {
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless: true, args: ["--no-sandbox", "--disable-gpu"],
  });
  const page = await browser.newPage(), errors = [];
  page.setDefaultTimeout(90000);
  page.on("pageerror", error => errors.push(error.message));
  await page.setRequestInterception(true);
  page.on("request", request => {
    if (request.url().startsWith("https://tile.openstreetmap.org/")) {
      return request.respond({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"/>' });
    }
    return request.url().startsWith(origin + "/") || /^(blob|data):/.test(request.url()) ? request.continue() : request.abort();
  });
  await page.setViewport({ width: 1440, height: 900 });
  // Fieldwork opens on Today. The photo editor has its own page in the menu.
  await page.goto(origin);
  await page.waitForSelector(".fa-page");
  await page.click('.fa-rail a[href="?view=photos"]');
  const button = label => `button[aria-label="${label}"]`;
  const click = label => page.click(button(label));
  const state = async () => page.$eval(".fw-app", root => [root.dataset.dirty, root.dataset.drawing]);
  const handles = ".fw-vertex-handle:not(.fw-edge-handle)";
  const waitPoints = n => page.waitForFunction((query, count) => document.querySelectorAll(query).length === count && document.querySelector(".fw-app").dataset.drawing === "false", {}, handles, n);
  const centre = async selector => {
    const box = await page.$eval(selector, el => { const r = el.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; });
    return box;
  };
  const drawAt = async (x, y) => {
    const point = await page.$eval(".fw-drawing-surface image", (image, x, y) => {
      const p = new DOMPoint(x * 1200, y * 800).matrixTransform(image.getScreenCTM());
      return [p.x, p.y];
    }, x, y);
    await page.mouse.click(...point);
  };
  await page.waitForSelector(".fw-drawing-surface image");
  await page.click(".fw-annotation-list button");
  await waitPoints(4);
  assert.deepEqual(await state(), ["false", "false"]);
  await click("Show only selected annotation");
  await click("Focus selected annotation");
  assert.notEqual(await page.$eval(".fw-canvas-scale output", el => el.value), "100%");
  await click("Show annotations");
  await waitPoints(0);
  await click("Show annotations");
  await click("Fit view");
  await waitPoints(4);
  const [cx, cy] = await centre(".fw-edge-handle");
  await page.mouse.move(cx, cy);
  await page.mouse.wheel({ deltaY: -120 });
  await page.waitForFunction(() => document.querySelector(".fw-canvas-scale output").value !== "100%");
  const zoomed = await centre(".fw-edge-handle");
  assert(Math.hypot(zoomed[0] - cx, zoomed[1] - cy) < 2, "wheel zoom preserves the cursor position");
  await click("Fit view");
  assert.deepEqual(await state(), ["false", "false"]);
  console.log("PASS isolation, focused view, image comparison and anchored wheel zoom leave geometry untouched");

  // One point and its following edge in the Tab order, even on large outlines.
  await page.$eval(".fw-drawing-surface", el => el.focus());
  await page.keyboard.press("Tab");
  const focused = () => page.evaluate(() => document.activeElement.getAttribute("aria-label"));
  assert.equal(await focused(), "Outline point 1");
  for (const [key, number] of [["PageUp", 4], ["Home", 1], ["End", 4], ["PageDown", 1], ["PageDown", 2]]) {
    await page.keyboard.press(key);
    assert.equal(await focused(), "Outline point " + number);
    assert.equal(await page.$eval(".fw-point-step span", e => e.textContent), number + " / 4");
  }
  await page.keyboard.press("Tab");
  assert.equal(await focused(), "Add a point on edge 2");
  await page.keyboard.press("Tab");
  assert.equal(await focused(), "Previous point");
  await page.keyboard.press("Enter");
  assert.equal(await focused(), "Previous point");
  assert.equal(await page.$eval(".fw-point-step span", e => e.textContent), "1 / 4");
  await click("Close point editor");
  assert.deepEqual(await state(), ["false", "false"]);
  console.log("PASS keyboard point navigation reaches the coordinate editor without changing the outline");

  const [x, y] = await centre(".fw-edge-handle");
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 45, y - 32, { steps: 4 });
  await page.mouse.up();
  await waitPoints(5);
  await page.waitForSelector(".fw-point-editor");
  assert.deepEqual(await state(), ["true", "false"], "pointer up after the midpoint unmounts ends the edit");
  const pointX = 'input[aria-label="Point X (pixels)"]';
  const movedX = await page.$eval(pointX, el => +el.value);
  assert(movedX > 600, "new point follows the pointer");
  await page.$eval(pointX, input => { input.focus(); input.select(); });
  await page.keyboard.type("612");
  await click("Apply coordinates");
  await page.waitForFunction(selector => document.querySelector(selector)?.value === "612", {}, pointX);
  await click("Previous point");
  await click("Next point");
  assert.equal(await page.$eval(pointX, el => +el.value), 612);
  await click("Remove selected point");
  await waitPoints(4);
  await click("Undo edit");
  await waitPoints(5);
  await click("Redo edit");
  await waitPoints(4);
  assert.deepEqual(await state(), ["false", "false"]);
  const corner = await centre(handles);
  await page.mouse.move(...corner);
  await page.mouse.down();
  await page.mouse.move(corner[0] + 27, corner[1] + 24);
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await waitPoints(4);
  assert.deepEqual(await state(), ["false", "false"], "Escape abandons a drag");
  await page.click(handles);
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(selector => +document.querySelector(selector)?.value === 289, {}, pointX);
  await click("Undo edit");
  console.log("PASS pointer capture, precise coordinates, point removal, undo, redo, drag cancellation and keyboard nudge");

  // Add a second point inside the first one's 12 px hit radius. The last
  // handle in paint order should not intercept a press on the first dot.
  const midpoint = await centre(".fw-edge-handle");
  await page.mouse.move(...midpoint);
  await page.mouse.down();
  await page.mouse.move(corner[0] + 8, corner[1] - 2, { steps: 3 });
  await page.mouse.up();
  await waitPoints(5);
  await page.mouse.click(...corner);
  assert.equal(await page.$eval(".fw-point-step span", e => e.textContent), "1 / 5");
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(selector => +document.querySelector(selector)?.value === 289, {}, pointX);
  await click("Undo edit");
  await click("Undo edit");
  await waitPoints(4);
  assert.deepEqual(await state(), ["false", "false"]);
  console.log("PASS dense outlines select and nudge the closest point");

  if (await page.$(".fw-point-editor")) await click("Close point editor");
  const edge = await centre(".fw-edge-handle");
  await page.keyboard.down("Shift");
  await page.mouse.move(...edge);
  await page.mouse.down();
  await page.mouse.move(edge[0] + 35, edge[1] - 21, { steps: 3 });
  await page.mouse.up();
  await page.keyboard.up("Shift");
  await waitPoints(4);
  const movedEdge = await centre(".fw-edge-handle");
  assert(Math.abs(movedEdge[0] - edge[0]) < 1 && Math.abs(movedEdge[1] - edge[1] + 21) < 1, "Shift slides a side along its normal");
  await click("Undo edit");
  assert.deepEqual(await state(), ["false", "false"]);
  await click("Line (L)");
  await drawAt(.1, .2);
  await drawAt(.4, .5);
  await page.keyboard.press("Enter");
  await waitPoints(2);
  await click("Undo edit");
  await click("Crop (C)");
  await drawAt(.2, .2);
  await drawAt(.7, .8);
  await page.waitForSelector(".fw-canvas .fw-save-view");
  await click("Undo edit");
  assert.deepEqual(await state(), ["false", "false"]);
  console.log("PASS perpendicular edge movement, line completion and reversible two-tap crop");

  await click("Polygon (G)");
  await drawAt(.3, .25);
  await drawAt(.65, .25);
  await page.keyboard.press("v");
  assert.equal(await page.$eval(button("Polygon (G)"), el => el.getAttribute("aria-pressed")), "true");
  await page.keyboard.press("Backspace");
  assert.match(await page.$eval(".fw-drawing-actions", el => el.innerText), /1 point/);
  await drawAt(.65, .25);
  await drawAt(.53, .6);
  await drawAt(.3, .25);
  await waitPoints(3);
  assert.deepEqual(await state(), ["true", "false"]);
  const note = ".fw-selection-detail textarea";
  await page.type(note, "Check tree cover");
  assert.equal(submissions, 0);
  const saveShortcut = async () => {
    await page.keyboard.down("Control");
    await page.keyboard.press("s");
    await page.keyboard.up("Control");
  };
  failSave = true;
  await saveShortcut();
  await page.waitForSelector(".fw-error");
  assert.deepEqual(await state(), ["true", "false"]);
  assert.equal(saved.revision, 1);
  assert.equal(await page.$eval(note, el => el.value), "Check tree cover");
  failSave = false;
  await page.focus(note);
  await saveShortcut();
  await page.waitForSelector('.fw-app[data-dirty="false"]');
  assert.equal(submissions, 2);
  assert.equal(saved.revision, 2);
  assert.equal(saved.annotations.length, 3);
  assert.equal(saved.annotations[2].notes, "Check tree cover");
  assert.deepEqual(saved.annotations[0].geometry.coordinates[0], ring);
  assert.equal(saved.status, "unreviewed");
  await page.reload();
  await page.waitForSelector(".fw-drawing-surface image");
  assert.equal(await page.$$eval(".fw-annotation-list button", rows => rows.length), 3);
  console.log("PASS drawing guard, point undo, polygon closure, notes, conflict recovery, save and reload");
  await page.setViewport({ width: 375, height: 812, hasTouch: true, isMobile: true });
  await page.waitForSelector(".fw-drawing-surface image");
  await page.tap(button("Expand canvas"));
  await page.waitForSelector('.fw-layout[data-wide="true"]');
  assert.equal(await page.$$eval(".fa-top,.fa-tabs", rows => rows.reduce((sum, e) => sum + e.offsetHeight, 0)), 0);
  await page.tap(button("Open inspector"));
  await page.waitForSelector(".fw-inspector.is-open");
  await page.waitForFunction(() => document.activeElement?.ariaLabel === "Close inspector");
  assert.equal(await page.$eval(".fw-main", el => el.inert), true);
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => document.activeElement?.ariaLabel === "Open inspector");
  assert.equal(await page.$eval(".fw-main", el => el.inert), false);
  await page.tap(button("Open inspector"));
  await page.tap(".fw-annotation-list button");
  await waitPoints(4);
  // A pinch can start right on a midpoint. It must not insert a vertex, clear the
  // selected outline or finish a drawing on either finger's release.
  const [pinchX, pinchY] = await centre(".fw-edge-handle");
  const startZoom = await page.$eval(".fw-canvas-scale output", el => parseFloat(el.value));
  const firstFinger = await page.touchscreen.touchStart(pinchX, pinchY);
  const secondFinger = await page.touchscreen.touchStart(pinchX + 40, pinchY + 45);
  await firstFinger.move(pinchX - 28, pinchY - 12);
  await secondFinger.move(pinchX + 75, pinchY + 64);
  await page.waitForFunction(initial => parseFloat(document.querySelector(".fw-canvas-scale output").value) > initial * 1.4, {}, startZoom);
  await secondFinger.end();
  await firstFinger.end();
  await waitPoints(4);
  assert.deepEqual(await state(), ["false", "false"]);
  await page.tap(button("Fit view"));
  console.log("PASS two-finger zoom starting on an edge cancels insertion without changing the selection or the document");
  await page.tap(handles);
  await page.waitForSelector(".fw-point-editor");
  await page.tap(button("Remove selected point"));
  await waitPoints(3);
  await page.tap(button("Undo edit"));
  await waitPoints(4);
  await page.tap(button("Restore panels"));
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  console.log("PASS mobile inspector, touch point editing and undo");

  saved = {
    ...saved, id: "map", adapter: "map", title: "Map test", source: { center: [145, -37], zoom: 16 },
    annotations: [{ id: "spot", geometry: { type: "Point", coordinates: [145, -37] } }],
  };
  await page.setViewport({ width: 1240, height: 800 });
  await page.goto(origin + "/?project=fixture&item=map");
  await page.waitForSelector(".fw-map.leaflet-container");
  await page.click(".fw-annotation-list button");
  await waitPoints(1);
  await page.click(handles);
  const longitude = 'input[aria-label="Point Longitude"]';
  await page.waitForSelector(longitude);
  assert.equal(await page.$eval(longitude, el => +el.value), 145);
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(selector => +document.querySelector(selector)?.value > 145, {}, longitude);
  await click("Undo edit");
  assert.deepEqual(await state(), ["false", "false"]);
  console.log("PASS map point keyboard movement and undo in geographic coordinates");

  // A minimal content-addressed scene uses exactly the protected asset reader used by real projects.
  project.id = "fixture-review";
  const image = asset(await readFile(resolve(root, "examples/fieldwork-scene.svg")), "image/svg+xml");
  const model = asset(Buffer.from(JSON.stringify({
    image_width: 1200, image_height: 800, model_signature: "fixture-model", image_sha256: image.sha256,
    pixel_to_meters: [[1, 0], [0, 1], [0, 0]], meters_to_pixel: [[1, 0], [0, 1], [0, 0]], groups: [],
    objects: [{ id: "area", label: "Test outline", kind: "building", source: "agent-proposal", status: "candidate",
      ring: ring.slice(0, -1).map(([x, y]) => [1200 * x, 800 * y]), model: { height_m: 4, height_verified: false } }],
  })), "application/json");
  saved = {
    ...saved, adapter: "addr-scene", projectId: project.id, id: "scene", title: "Comparison test",
    source: { image, model, sceneId: "scene", modelSignature: "fixture-model", imageSha256: image.sha256, width: 1200, height: 800 },
    annotations: [{ id: "area", geometry: { type: "Polygon", coordinates: [ring] }, properties: { addr: { objectId: "area" } } }],
  };
  await page.goto(origin + "/?project=fixture-review&item=scene");
  await page.waitForSelector(".fw-drawing-surface image");
  await waitPoints(4);
  const approve = '[data-testid="fw-outline-looks-right"]';
  assert.equal(await page.$eval(approve, el => el.disabled), false);
  await click("Show annotations");
  await waitPoints(0);
  assert.equal(await page.$eval(approve, el => el.disabled), true);
  await page.$eval(".fw-drawing-surface", el => el.focus());
  await page.keyboard.press("Enter");
  await click("Show annotations");
  await page.select('[aria-label="Object class filter"]', "tree");
  await page.waitForSelector(approve, { hidden: true });
  await page.$eval(".fw-drawing-surface", el => el.focus());
  await page.keyboard.press("x");
  await page.select('[aria-label="Object class filter"]', "all");
  await waitPoints(4);
  await page.select('[aria-label="Scene layer"]', "prediction");
  await waitPoints(0);
  assert.equal(await page.$(approve), null);
  assert.equal(await page.$eval(".fw-scene-inspector .fw-inspector-fields", el => el.disabled), true);
  assert.equal(await page.$(button("Polygon (G)")), null);
  await page.setViewport({ width: 390, height: 844 });
  await page.waitForSelector(".fw-scene-filters-toggle", { visible: true });
  assert.equal(await page.$eval(".fw-scene-filterbar", el => el.offsetHeight), 0);
  await page.click(".fw-scene-filters-toggle");
  await page.waitForSelector(".fw-scene-filterbar", { visible: true });
  assert.deepEqual(await state(), ["false", "false"]);
  assert.equal(submissions, 2, "review checks never attempt a save");
  assert.deepEqual(errors, []);
  console.log("PASS prediction is read only, hidden outlines cannot be answered and phone filters are reachable");
} finally {
  await browser?.close();
  await new Promise(done => server.close(done));
}
