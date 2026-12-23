// Headless checks for the public demos. The editor remains in memory.
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const output = process.env.SHOT_DIR || path.join(tmpdir(), "addr-platform");
mkdirSync(output, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    if (request.url().includes("address-roofs.json") || request.method() !== "GET" && !request.url().includes("_next/")) {
      errors.push(request.method() + " " + request.url());
    }
  });
  page.setDefaultTimeout(120000);
  const shot = name => page.screenshot({ path: path.join(output, name + ".png") });
  const centre = selector => page.$eval(selector, el => el.scrollIntoView({ block: "center", behavior: "instant" }));
  const text = selector => page.$eval(selector, el => el.innerText);
  const fingerprint = () => page.$eval("#studio svg[role=img]", svg => svg.innerHTML);
  const scan = '[data-scan] input[type="range"]', sun = '#studio input[type="range"]';
  const read = selector => page.$eval(selector, el => el.value);
  const active = name => page.$eval(name, el => el.getAttribute("aria-pressed") === "true");
  const waitForFrame = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  for (const [width, height] of [[1440,900],[390,844]]) {
    const mobile = width < 600;
    await page.setViewport({ width, height, hasTouch: mobile, isMobile: mobile });
    // Wait for the client bundles before sending a single, non-replayed hover.
    await page.goto(base, { waitUntil: "networkidle0" });
    const click = selector => mobile ? page.tap(selector) : page.click(selector);
    await page.waitForSelector(scan);
    await page.evaluate(async () => {
      await document.fonts.ready;
      // Decode all screenshots' assets up front, including lazy images far below the fold.
      await Promise.all([...document.images].map(el => {
        el.loading = "eager";
        return el.decode();
      }));
    });
    await shot(width+"-hero");
    assert.equal(await page.$(".maplibregl-canvas"), null);
    const products = 'button[aria-controls="products"]', features = 'button[aria-controls="features"]';
    const find = '#products a[href="#community"]', community = '#community [role=combobox]';
    await page.waitForSelector('header nav a[href="/community"]', { visible: true });
    if (mobile) {
      const menu = 'button[aria-controls="platform-links"]';
      await click(menu);
      await page.waitForSelector("#platform-links", { visible:true });
      await page.waitForSelector('header nav a[href="/brief"]', { visible:true });
      await click(products);
      await page.waitForSelector(find, { visible: true });
      await click(features);
      await page.waitForSelector('#features a[href="#layers"]', { visible: true });
      await page.waitForSelector(find, { hidden: true });
      await shot(width+"-menu");
      await page.keyboard.press("Escape");
      await page.waitForSelector("#platform-links", { hidden:true });
      assert.equal(await page.$eval(menu, el => el === document.activeElement), true);
      await click(menu);
    } else {
      await page.waitForSelector('header nav a[href="/brief"]', { visible:true });
      await page.hover(products);
      await page.waitForSelector(find, { visible: true });
      await page.hover('#products a[href="#studio"]');
      await page.waitForFunction(() => document.querySelectorAll('#products a[href="#studio"]').length===2);
      await shot(width+"-menu");
      await page.keyboard.press("Escape");
      await page.waitForSelector(find, { hidden: true });
      assert.equal(await page.$eval(products, el => el === document.activeElement), true);
      await page.keyboard.press("Enter");
    }
    if (mobile) await click(products);
    await page.waitForSelector(find, { visible: true });
    await click(find);
    await page.waitForFunction(() => location.hash==="#community");
    await page.waitForSelector(find, { hidden: true });
    await waitForFrame();
    assert(await page.evaluate(() => document.querySelector("#community-title").getBoundingClientRect().top >=
      document.querySelector("header").getBoundingClientRect().bottom));
    await shot(width+"-community");
    await click(community);
    await page.waitForSelector('#community [role=option][href="/community?place=VIC"]', { visible:true });
    await page.keyboard.press("ArrowDown");
    assert.equal(await page.$eval('#community [aria-selected=true]', el => el.getAttribute("href")), "/community");
    await page.keyboard.press("Escape");
    await page.waitForSelector('#community [role=listbox]', { hidden:true });
    await page.evaluate(() => window.scrollTo({top:0, behavior:"instant"}));
    await page.focus(scan);
    await page.keyboard.press("Home");
    assert.equal(await read(scan), "0");
    await shot(width+"-survey");
    await page.keyboard.press("End");
    assert.equal(await read(scan), "100");
    await centre("#studio");
    const links = await page.$$eval('#studio a[href*="studio="]', nodes => nodes.map(a => a.href));
    assert.equal(new URL(links[0]).searchParams.get("studio"), "1");
    if (await page.$('#neighbourhood a[href*="address="]')) {
      assert.equal(new URL(links[1]).searchParams.get("studio"), "photo");
      assert.equal(new URL(links[1]).searchParams.get("address"), new URL(links[0]).searchParams.get("address"));
    }
    const initial = await fingerprint();
    await click('[aria-label="Rotate sample right"]');
    await waitForFrame();
    assert.notEqual(await fingerprint(), initial);
    await click('[aria-label="Rotate sample left"]');
    await waitForFrame();
    assert.equal(await fingerprint(), initial);
    await shot(width+"-studio");
    const view = i => '#studio [role=group] button:nth-child('+i+')';
    for (const i of [2,3,1]) {
      await click(view(i));
      await waitForFrame();
      assert(await active(view(i)));
      assert.equal(await fingerprint() === initial, i === 1);
      if (i !== 1) await shot(width+(i === 2 ? "-plan" : "-wireframe"));
    }
    await page.focus(sun);
    await page.keyboard.press("End");
    await waitForFrame();
    assert.equal(await read(sun),"80");
    assert.notEqual(await fingerprint(), initial);
    await shot(width+"-sun");
    await centre("#neighbourhood");
    const filter = i => '#neighbourhood [role=group] button:nth-child('+i+')';
    for (const i of [2,3,1]) {
      await click(filter(i));
      await waitForFrame();
      assert(await active(filter(i)));
      const summary = await text("#street-preview figcaption");
      if (i===2) assert(Number(summary.match(/([\d.]+) m²/)[1]) >= 200);
      if (i===3) assert.match(summary, /[1-9]\d* tree crown/);
      await click('[aria-label="Next matching lot"]');
      await waitForFrame();
      assert.notEqual(await text("#street-preview figcaption"), summary);
      if (i===3) await shot(width+"-street");
    }
    await centre("#fieldwork");
    const handle = '#fieldwork button[aria-label^="Adjust"]';
    const amount = "#fieldwork output strong";
    const reset = "#fieldwork figcaption button:last-of-type";
    assert.equal(await text(amount), "0.0%");
    const pos = await page.$eval(handle, el => {
      const r = el.getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2];
    });
    if (mobile) {
      await page.touchscreen.touchStart(...pos);
      await page.touchscreen.touchMove(pos[0]+21,pos[1]-18);
      await page.touchscreen.touchEnd();
    } else {
      await page.mouse.move(...pos);
      await page.mouse.down();
      await page.mouse.move(pos[0]+52,pos[1]-35,{steps:6});
      await page.mouse.up();
    }
    await waitForFrame();
    const moved = await text(amount);
    assert.match(moved,/^\+/);
    await click(reset);
    await page.focus(handle);
    await page.keyboard.press("ArrowRight");
    await waitForFrame();
    assert.notEqual(await text(amount),"0.0%");
    await page.keyboard.press("Enter");
    await waitForFrame();
    const fitted = await text(amount);
    assert.match(fitted,/^\+/);
    assert.notEqual(fitted, moved);
    await shot(width+"-fitted");
    await click(reset);
    await waitForFrame();
    assert.equal(await text(amount), "0.0%");
    await click("#workflows article:nth-child(2) a");
    await page.waitForSelector('#layers [data-overlay="trees"]');
    assert.equal(await read("#layer-inspection select"), "buildings");
    assert.equal(await page.$$eval("#layer-inspection [data-overlay]", nodes => nodes.length), 2);
    await click('footer [href="#search"]');
    await waitForFrame();
    assert.equal(await page.evaluate(() => document.activeElement.matches('input[role="combobox"]')),true);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  }
  assert.deepEqual(errors, []);
  console.log("Verified desktop and touch menus, community lookup, survey split, roof views, shadows, lot filters, corner edits, keyboard controls, workflow presets and address focus.");
} finally {
  await browser.close();
}
