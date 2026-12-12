import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import puppeteer from "puppeteer-core";

const origin = process.env.APP_URL || "http://127.0.0.1:3008";
const id = process.argv[2] || process.env.ROOF_SCENE || "mooroolbark-50011498-17-118443-80406";
const object = process.argv[3] || process.env.ROOF_OBJECT || "197c06aee5740fb9";
const scene = JSON.parse(await readFile(path.join("data/scenes", id, "latest.json"), "utf8"));
const q = new URLSearchParams({ id, object, version: scene.model_signature });
const response = await fetch(origin + "/api/scenes/roof-network?" + q);
assert.equal(response.status, 200, await response.clone().text());
const data = await response.json();
assert.ok(["image_reviewed", "optical_fit", "original"].includes(data.status));
const hasProposal = !!data.revised.length || (data.input === "aerial_seed" && !!data.before.length);
const proposalLines = data.revised.length ? data.revised : data.before;
assert.ok(hasProposal || data.modelRetrace?.lines.length || data.modelDrawing?.reviewQueue?.length);
if (id === "mooroolbark-50011498-17-118443-80406" && object === "197c06aee5740fb9") {
  assert.equal(data.status, "image_reviewed");
  assert.equal(data.before.length, 7);
  assert.equal(data.revised.length, 11);
  assert.equal(data.visibleSeams.length, 6);
  assert.equal(data.fitAudit.needsRetrace, true);
  assert.equal(data.modelDrawing.strategy, "image");
  assert.ok(data.modelRetrace.lines.length > 0);
  assert.notDeepEqual(data.modelRetrace.lines, data.revised);
}
q.set("version", "f".repeat(64));
assert.equal((await fetch(origin + "/api/scenes/roof-network?" + q)).status, 409);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true, args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(60000);
  page.setDefaultNavigationTimeout(60000);
  await page.setViewport({ width: 1420, height: 960 });
  const sceneLink = new URLSearchParams({ scene: id, object, layer: "model" });
  if (process.argv[2]) {
    sceneLink.set("frame", "all"); sceneLink.set("lots", "all"); sceneLink.set("status", "all");
  }
  await page.goto(origin + "/scenes?" + sceneLink, { waitUntil: "domcontentloaded" });
  const main = 'g[aria-label="Selected roof structure"]';
  const coords = rows => rows.map(row => row.points.flat());
  const mainCoords = () => page.$$eval(main+' line:not([data-unclassified])', nodes =>
    nodes.map(n=>["x1","y1","x2","y2"].map(k=>Number(n.getAttribute(k)))));
  const learnedRows = data.modelDrawing?.strategy === "augmented" ? data.modelDrawing.lines : data.modelRetrace?.lines;
  const defaultView = data.status === "image_reviewed" ? "proposal"
    : learnedRows?.length && data.modelDrawing?.strategy !== "geometry" ? "model"
    : hasProposal && !data.foldAudit?.needsRetrace ? "proposal" : "saved";
  const defaultDrawing = defaultView === "model" ? "learned" : defaultView === "proposal" ? data.status : "saved";
  await page.waitForSelector('[aria-label="Main roof drawing"]', {timeout: 60000});
  await page.waitForSelector(main + '[data-drawing="' + defaultDrawing + '"]', {timeout: 60000});
  assert.deepEqual(await mainCoords(), coords(defaultView === "model" ? learnedRows : defaultView === "proposal" ? proposalLines : data.before));
  const control = await page.waitForSelector("details.scene-network summary", { timeout: 60000 });
  await control.click();
  const panelCoords = el => el.$$eval("polyline[data-fold-id]", nodes => nodes.map(n=>n.getAttribute("points").split(/[ ,]/).map(Number)));
  if (hasProposal) {
    if (defaultView !== "proposal") {
      const proposal = await page.waitForSelector('details.scene-network [aria-label="Roof drawing"] button[data-view="proposal"]', {timeout: 45000});
      await proposal.click();
    }
    const panel = await page.waitForSelector('details.scene-network svg[aria-label^="Proposed"]', { timeout: 45000 });

    assert.deepEqual(await panelCoords(panel), await mainCoords());
    assert.deepEqual(await mainCoords(), coords(proposalLines));
    if (data.visibleSeams?.length) {
      assert.equal((await page.$$(main+" line[data-unclassified]")).length,data.visibleSeams.length);
      const toggle = await page.waitForSelector('.scene-roof-legend input[aria-label="Unclassified seams"]');
      await toggle.click();
      await page.waitForSelector(main+" line[data-unclassified]", { hidden: true });
      assert.equal((await page.$$(main+" line[data-unclassified]")).length,0);
      assert.equal((await panel.$$("polyline:not([data-fold-id])")).length,0);
    }
  }
  const saved = await page.waitForSelector('details.scene-network [aria-label="Roof drawing"] button[data-view="saved"]', { visible: true, timeout: 60000 });
  await saved.click();
  const earlier = await page.waitForSelector('details.scene-network svg[aria-label^="Earlier"]');
  assert.deepEqual(await panelCoords(earlier), coords(data.input==="aerial_seed" ? [] : data.before));
  assert.deepEqual(await mainCoords(), await panelCoords(earlier));
  const source = await earlier.$eval("image", img => img.getAttribute("href"));
  assert.ok(source.includes(scene.image_sha256));
  assert.equal((await page.evaluate(async url => (await fetch(url)).status, source)), 200);
  if (hasProposal) {
    await page.click('[aria-label="Main roof drawing"] button[data-view="proposal"]');
    await page.waitForSelector(main+'[data-drawing="'+data.status+'"]');
    assert.deepEqual(await mainCoords(), coords(proposalLines));
  }
  if (learnedRows?.length) {
    await page.click('[aria-label="Main roof drawing"] button[data-view="model"]');
    await page.waitForSelector(main+'[data-drawing="learned"]');
    const modelPanel = await page.waitForSelector('details.scene-network svg[aria-label^="AI model"]');
    assert.deepEqual(await mainCoords(), coords(learnedRows));
    assert.deepEqual(await panelCoords(modelPanel), coords(learnedRows));
    assert.equal(await modelPanel.$eval("image", img => img.getAttribute("href")), source);
    const possibleValleys = data.modelRetrace.visibleSeams.filter(s => s.possibleKind === "valley");
    if (possibleValleys.length) {
      const checkbox = await page.waitForSelector('.scene-roof-legend input[aria-label="Unclassified seams"]');
      if (!(await checkbox.evaluate(el => el.checked))) await checkbox.click();
      await page.waitForSelector(main + " line[data-possible-valley]");
      const onMap = await page.$$eval(main + " line[data-possible-valley]", nodes => nodes.map(n => [
        n.getAttribute("x1"), n.getAttribute("y1"), n.getAttribute("x2"), n.getAttribute("y2"),
      ].map(Number)));
      assert.deepEqual(onMap, coords(possibleValleys));
      assert.equal(await modelPanel.$$eval("polyline[data-possible-valley]", nodes => nodes.length), possibleValleys.length);
    }
    const queue = data.modelDrawing.reviewQueue ?? [];
    if (queue.length) {
      const focus = await page.waitForSelector("details.scene-network input[data-priority-checks]");
      await focus.click();
      await page.waitForFunction((n) => document.querySelectorAll('details.scene-network polyline[data-possible-valley]').length === n, {}, queue.length);
      assert.deepEqual(await mainCoords(), coords(data.modelDrawing.lines));
      assert.deepEqual(await page.$$eval(main + " line[data-possible-valley]", nodes => nodes.map(n =>
        ["x1", "y1", "x2", "y2"].map(key => Number(n.getAttribute(key))))), coords(queue));
      for (const model of ["experimental", "traces", "current"]) {
        const selector = "details.scene-network select[data-valley-model]";
        const response = page.waitForResponse(resp => {
          const url = new URL(resp.url());
          return url.pathname === "/api/scenes/roof-network" && url.searchParams.get("valleyChecks") === (model === "current" ? null : model);
        });
        await page.select(selector, model);
        const active = await response;
        assert.equal(active.status(), 200);
        const drawing = await active.json();
        assert.equal(!!drawing.modelRetrace.reviewCheckpointSha256, model === "experimental");
        assert.equal(!!drawing.modelDrawing.valleyTraceSha256, model === "traces");
        assert.deepEqual(drawing.modelRetrace.visibleSeams, data.modelRetrace.visibleSeams);
        if (model !== "traces") assert.deepEqual(drawing.modelDrawing.lines, data.modelDrawing.lines);
        assert.equal(drawing.modelDrawing.reviewQueue.length, queue.length);
        await page.waitForFunction((sel, value) => document.querySelector(sel)?.value === value, {}, selector, model);
        assert.deepEqual(await mainCoords(), coords(drawing.modelDrawing.lines));
        assert.deepEqual(await page.$$eval(main + " line[data-possible-valley]", nodes => nodes.map(n =>
          ["x1", "y1", "x2", "y2"].map(k => Number(n.getAttribute(k))))), coords(drawing.modelDrawing.reviewQueue));
      }
      await page.click("details.scene-network input[data-priority-checks]");
    }
    if (process.argv[4]) {
      const comparison = await page.$("details.scene-network[open]");
      await comparison.screenshot({path: process.argv[4]});
    }
  }
  const directQuery = new URLSearchParams({ id, object, version: scene.model_signature, valleyChecks: "direct" });
  const directResponse = await fetch(origin+"/api/scenes/roof-network?"+directQuery);
  assert.equal(directResponse.status, 200);
  const direct = await directResponse.json();
  assert.equal(direct.sourceSha256, scene.image_sha256);
  assert.equal(direct.modelRetrace.version, "direct-valleys-v8");
  assert.ok(direct.modelRetrace.lines.every(line => line.kind === "valley" && line.source === "directValleyNet"));
  const directCoords = coords(direct.modelRetrace.lines);
  await page.click('details.scene-network [data-view="direct"]');
  await page.waitForSelector(main+'[data-drawing="direct"]');
  assert.deepEqual(await mainCoords(), directCoords);
  const directPanel = await page.waitForSelector('details.scene-network svg[aria-label^="Direct valley"]');
  assert.deepEqual(await panelCoords(directPanel), directCoords);
  assert.equal(await directPanel.$$("polyline:not([data-fold-id])").then(nodes=>nodes.length), 0);
  assert.equal(new URL(page.url()).searchParams.get("valleys"), "direct");
  const requests = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.pathname === "/api/scenes/roof-network") requests.push(url.searchParams.get("valleyChecks"));
  });
  await page.reload({waitUntil:"domcontentloaded"});
  await page.waitForSelector(main+'[data-drawing="direct"]');
  assert.ok(requests.includes("direct") && requests.every(v=>v==="direct"));
  assert.deepEqual(await mainCoords(), directCoords);
  for (const [mode,version] of [["crests","direct-roof-crests-v9"],["detail","direct-roof-crests-v10"],["wings","direct-roof-ridges-v11"],["continuity","direct-roof-valleys-v13"],["recovery","direct-roof-valleys-v14"],["distinct","distinct-roof-folds-v15"],["guarded","guarded-fold-review-v17.1"],["axes","single-roof-fold-axes-v18"],["steps","stepped-wing-ridges-v19"],["weighted","learned-valley-weights-v24"],["gables","gable-checked-folds-v23.1"]]) {
    const valleyDrawing = mode === "continuity" || mode === "recovery" || mode === "distinct" || mode === "guarded" || mode === "axes" || mode === "steps" || mode === "weighted" || mode === "gables";
    const crestQuery = new URLSearchParams({id, object, version: scene.model_signature, valleyChecks: mode});
    const crestResponse = await fetch(origin + "/api/scenes/roof-network?" + crestQuery);
    assert.equal(crestResponse.status, 200);
    const crest = await crestResponse.json();
    assert.equal(crest.sourceSha256, scene.image_sha256);
    assert.equal(crest.modelRetrace.version, version);
    if (!valleyDrawing) assert.deepEqual(coords(crest.modelRetrace.lines.filter(l=>l.kind==="valley")), directCoords);
    await page.click(`[aria-label="Main roof drawing"] button[data-view="${mode}"]`);
    await page.waitForSelector(main+`[data-drawing="${mode}"]`);
    assert.equal(new URL(page.url()).searchParams.get("valleys"), mode);
    const pointCoords = el => el.$$eval("circle[data-apex-id]", nodes => nodes.map(n=>
      ["cx","cy"].map(k=>Number(n.getAttribute(k)))));
    const expectedPoints = crest.modelRetrace.apexes.map(p=>p.point);
    assert.deepEqual(await mainCoords(), coords(crest.modelRetrace.lines));
    assert.deepEqual(await pointCoords(await page.$(main)), expectedPoints);
    await page.click("details.scene-network summary");
    const crestPanel = await page.waitForSelector('details.scene-network svg[aria-label^="Predicted roof crests"]');
    assert.deepEqual(await panelCoords(crestPanel), coords(crest.modelRetrace.lines));
    assert.deepEqual(await pointCoords(crestPanel), expectedPoints);
    const crossingCoords = () => crestPanel.$$eval("circle[data-ridge-crossing]", ns =>
      ns.map(n => ["cx", "cy"].map(attr => Number(n.getAttribute(attr)))));
    const checkValleys = async rows => {
      const target = coords(rows.filter(r => r.kind === "valley"));
      const visible = '[data-fold-kind="valley"][stroke-dasharray="5 3"]';
      assert.deepEqual(await page.$$eval(main + " line" + visible, ns => ns.map(n =>
        ["x1", "y1", "x2", "y2"].map(k => Number(n.getAttribute(k))))), target);
      assert.deepEqual(await crestPanel.$$eval("polyline" + visible, ns => ns.map(n =>
        n.getAttribute("points").split(/[ ,]/).map(Number))), target);
    };
    if (valleyDrawing) {
      assert.deepEqual(await crossingCoords(), crest.ridgeCrossingsForReview.automatic.map(c => c.point));
      await checkValleys(crest.modelRetrace.lines);
    }
    if (mode === "detail" || mode === "wings" || valleyDrawing) {
      const review = crest.modelRetrace.reviewCrests;
      await page.click("details.scene-network input[data-crest-review]");
      assert.deepEqual(await mainCoords(), coords(review.lines));
      assert.deepEqual(await panelCoords(crestPanel), coords(review.lines));
      assert.deepEqual(await pointCoords(crestPanel), review.apexes.map(p=>p.point));
      if (valleyDrawing) {
        assert.deepEqual(await crossingCoords(), crest.ridgeCrossingsForReview.review.map(c => c.point));
        await checkValleys(review.lines);
      }
      if (mode === "wings" || valleyDrawing) {
        assert.equal(new URL(page.url()).searchParams.get("crestReview"), "1");
        await page.reload({waitUntil:"domcontentloaded"});
        await page.waitForSelector(main+`[data-drawing="${mode}"]`);
        assert.deepEqual(await mainCoords(), coords(review.lines));
        assert.ok(await page.$eval(".scene-roof-legend input[data-crest-review]", e=>e.checked));
      }
      await page.click(".scene-roof-legend input[data-crest-review]");
      assert.deepEqual(await mainCoords(), coords(crest.modelRetrace.lines));
      assert.equal(new URL(page.url()).searchParams.get("crestReview"), null);
    }
    requests.length = 0;
    await page.reload({waitUntil:"domcontentloaded"});
    await page.waitForSelector(main+`[data-drawing="${mode}"]`);
    assert.ok(requests.includes(mode) && requests.every(v=>v===mode));
    assert.deepEqual(await mainCoords(), coords(crest.modelRetrace.lines));
    assert.deepEqual(await pointCoords(await page.$(main)), expectedPoints);
  }
  await page.click('[aria-label="Main roof drawing"] button[data-view="saved"]');
  await page.waitForSelector(main+'[data-drawing="saved"]');
  assert.deepEqual(await mainCoords(), coords(data.input==="aerial_seed" ? [] : data.before));
  assert.equal(new URL(page.url()).searchParams.get("valleys"), null);
  console.log(`Verified the main canvas, original aerial, comparison controls and public drawings including the gable junction check for ${id}/${object}.`);
} finally {
  await browser.close();
}
