import puppeteer from "puppeteer-core";
import { mkdirSync } from "node:fs";
import { graphicsArgs, mapReady } from "./browser-graphics.mjs";

const url = process.env.APP_URL || "http://localhost:3008";
const chrome =
  process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const outDir = process.env.SHOT_DIR || "/tmp/addr-verify";

const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 90000;
mkdirSync(outDir, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: "new",
  timeout,
  protocolTimeout:Math.max(timeout,180000),
  args: [...graphicsArgs(), "--window-size=1400,900"],
});

const page = await browser.newPage();
page.setDefaultTimeout(timeout);
await page.setViewport({ width: 1400, height: 900, deviceScaleFactor: 1 });

const errors = [];
const tileRequests = [];
page.on("pageerror", (error) => errors.push(`[pageerror] ${error.message}`));
page.on("console", (message) => {
  if (message.type() === "error") errors.push(`[console] ${message.text()}`);
});
page.on("request", (request) => {
  if (request.url().includes("/tiles/")) tileRequests.push(request.url());
});
page.on("response", response => {
  if (response.status() >= 400) console.log(`HTTP ${response.status()}: ${response.url()}`);
});

async function waitForStyle(property = false) {
  try {
    await page.waitForFunction(mapReady, {}, {property,satellite:property});
  } catch (error) {
    const pending = await page.evaluate(() => {
      const map = window.__addrMap;
      return map ? Object.keys(map.getStyle()?.sources ?? {}).filter(id=>!map.isSourceLoaded(id)) : null;
    }).catch(()=>null);
    console.error("Map style unavailable", {property,pending,errors});
    throw error;
  }
}

try {
  await page.goto(new URL("/map", url).href, { waitUntil: "domcontentloaded", timeout:Math.max(timeout,120000) });
  await page.waitForSelector('button[title="Toggle Satellite Imagery"]', { visible: true });
  await waitForStyle();
  await page.click('button[title="Toggle Satellite Imagery"]');
  await page.waitForSelector('button[title="Toggle Satellite Imagery"][aria-pressed="true"]', { visible: true });
  await waitForStyle(true);
  await page.screenshot({ path: `${outDir}/map.png` });

  const studioLauncher = await page.waitForSelector('button[title^="Launch Deep 3D Satellite Studio"]', {visible:true});
  await studioLauncher.click();
  await page.waitForSelector('button[title="Close Deep 3D Studio"]', {visible:true});
  await page.waitForSelector("dialog[open] .studio-metrics", { visible: true });
  await page.waitForSelector('dialog[open] .studio-view[aria-busy="false"]', { visible: true });
  await page.screenshot({ path: `${outDir}/studio.png` });
} finally {
  await browser.close();
}

console.log(`tile requests: ${tileRequests.length}`);
console.log("studio opened");
if (errors.length > 0) {
  console.log("errors:");
  for (const error of errors.slice(0, 10)) console.log(`  ${error}`);
}
if (tileRequests.length === 0) {
  console.log("FAIL: no vector tile requests were made");
  process.exit(1);
}
if (errors.length > 0) {
  console.log("FAIL: page errors detected");
  process.exit(1);
}
console.log(`OK: screenshots in ${outDir}`);
