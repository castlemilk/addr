// Offline browser journey through the local register, district and navigation map.
// Requires both street and explorer snapshots. Never submits a scene or a human review.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { browserDownloads } from "./browser-downloads.mjs";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const output = process.env.SHOT_DIR || path.join(tmpdir(),"addr-explorer");
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 120000;
const uuid = "32db808e-1bd3-454c-a020-8512ee05b6e5";
const profile = "?address=29790&addressUuid="+uuid;
const street = "/explore"+profile+"&layer=street";
const map = "/map"+profile+"&lat=-37.79043960571289&lon=145.3125228881836";
const district = "/explore?view=area&suburb=MOOROOLBARK-VICMAP&metric=strip";
const browser = await puppeteer.launch({
  executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless:true, protocolTimeout:Math.max(timeout,180000),
  args:graphicsArgs(),
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror",error=>errors.push(error.message));
page.setDefaultTimeout(timeout);
mkdirSync(output,{recursive:true});
const downloads = mkdtempSync(path.join(tmpdir(),"addr-downloads-"));
const file = await browserDownloads(browser,downloads,timeout);
const visit = route=>page.goto(base+route,{waitUntil:"domcontentloaded"});
const shown = selector=>page.waitForSelector(selector,{visible:true});
const click = async selector=>{await shown(selector);await page.click(selector);};
const shot = async name=>{
  await page.evaluate(()=>document.fonts.ready);
  const spill=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
  assert(spill<=1,name+" overflows by "+spill+"px");
  await page.screenshot({path:path.join(output,"explorer-"+name+".png")});
};
const text = selector=>page.$eval(selector,e=>e.innerText);
const count = selector=>page.$$eval(selector,e=>e.length);
const selectLayer = async name=>{
  await page.evaluate(name=>Array.from(document.querySelectorAll(".ex-tabs button")).find(b=>b.textContent===name).click(),name);
  await page.waitForFunction(name=>document.querySelector('.ex-tabs [aria-pressed="true"]')?.textContent===name,{},name);
};
async function property(title) {
  await page.waitForFunction(title=>document.querySelector(".ex-board") &&
    document.querySelector(".address-top h1")?.textContent.includes(title) && !document.querySelector(".ex-status"),{},title);
  assert.equal(await count("main [role=alert]"),0);
}
async function addressInput(value) {
  const input='input[role="combobox"]';
  await click(input);
  await page.click(input,{clickCount:3});
  await page.keyboard.press("Backspace");
  await page.type(input,value);
  await page.waitForFunction(value=>Array.from(document.querySelectorAll('[role="option"]'))
    .some(e=>e.innerText.toLowerCase().includes(value.toLowerCase())),{},value);
  await page.evaluate(value=>Array.from(document.querySelectorAll('[role="option"]'))
    .find(e=>e.innerText.toLowerCase().includes(value.toLowerCase())).click(),value);
}
const waitMap = active=>page.waitForFunction(active=>{
  const m=window.__addrMap;
  if (!m?.getLayer("selected-property-lines") || m.isMoving()) return false;
  const roles=m.queryRenderedFeatures({layers:["selected-property-lines"]}).map(f=>f.properties.role);
  return roles.includes("property") && roles.includes("nature_strip")===active;
},{},active);
const api = async (route,status=200)=>{
  const response=await fetch(base+route);
  assert.equal(response.status,status,route);
  assert.match(response.headers.get("cache-control"),/no-store/);
  return response.json();
};
try {
  await page.setViewport({width:1380,height:970});
  await visit(street);
  await property("27 Cambridge Road");
  await shown('.ex-plan[data-photo="true"]');
  assert.match(await text(".ex-insights"),/933 m²/);
  assert.match(await text(".ex-insights"),/26.5 m/);
  assert.equal(await count('[data-kind="streetPoint"]'),6);
  await click(".ex-cover input");
  await shown(".ex-plan [data-surface] path");
  await shot("street");
  await click(".ex-layers summary");
  await click('.ex-layers [data-layer="path"]');
  await page.waitForSelector('.ex-mark[data-kind="path"]',{hidden:true});
  await click('.ex-layers [data-layer="path"]');
  await click(".ex-layers summary");
  await click('.ex-zoom [aria-label="Zoom in"]');
  await click('.ex-zoom [aria-label="Fit site"]');
  await click('.ex-breakdown button');
  await shown(".ex-object-title");
  assert.match(await text(".ex-object-title"),/footpath/);
  assert.equal(new URL(page.url()).searchParams.get("item"),"side-0-path");
  await page.reload({waitUntil:"domcontentloaded"});
  await property("27 Cambridge Road");
  assert.match(await text(".ex-object-title"),/footpath/);
  assert(await page.$eval(".ex-cover input",el=>el.checked),"surface detail survives reload");
  await click(".ex-back");
  await page.type('input[aria-label="Filter features"]',"Vicmap Tree Urban");
  assert.equal(await count(".ex-table tbody tr"),6);
  const csv=await file("addr-29790.csv",()=>click(".ex-downloads button:first-child"));
  assert.equal(csv.trim().split("\r\n").length,7);
  assert(csv.includes(uuid));
  const geo=JSON.parse(await file("addr-29790.geojson",()=>click(".ex-downloads button:last-child")));
  assert.equal(geo.features.length,6);
  assert(geo.features.every(f=>f.geometry.type==="Point" && f.properties.addressUuid===uuid &&
    Math.abs(f.geometry.coordinates[0]-145.3125)<.001 && Math.abs(f.geometry.coordinates[1]+37.79044)<.001));
  await click(".ex-table tbody tr:first-child button");
  await shown('.ex-mark[data-selected="true"][data-kind="streetPoint"]');
  await selectLayer("Overview");
  assert((await count(".ex-measures button"))>=10);
  await selectLayer("Buildings");
  assert.match(await text(".ex-insights"),/321.5 m²/);
  await selectLayer("Trees");
  await shown(".ex-bars");
  if (await count('[aria-label="Height comparison"]')) {
    await click('[aria-label="Height comparison"] button:nth-child(2)');
    assert.match(await text(".ex-insights"),/nearby trees across photos/);
    assert.match(await text(".ex-insights"),/LiDAR/);
    await shot("trees");
  } else if (process.env.ADDR_EXPLORER_STUDY==="1") throw Error("Missing local trial overlay");
  await selectLayer("Ground");
  await selectLayer("Objects");
  await selectLayer("Tree survey");
  assert.equal(await count(".ex-table tbody tr"),20);
  console.log("Passed linked overlays, all property tabs, reload, georeferenced GeoJSON and filtered CSV.");
  await visit("/explore?address=25192&layer=street");
  await property("8 Yates Court");
  await shown('.ex-mark[data-kind="crossing"]');
  await visit("/explore?address=25070&layer=street");
  await property("67 Hull Road");
  assert.match(await text(".ex-insights"),/mapped frontage/);
  assert.equal(await count(".ex-cover"),0);
  await shot("unresolved");
  const service=await api("/api/explore?address=29839");
  assert(service.metrics.frontage>18 && service.metrics.strip==null);
  await visit("/explore?address=2");
  await property("Macarthur Street");
  assert.match(await text(".ex-insights"),/Building outlines/);
  await visit("/explore?address=843");
  await property("Pirrama Road");
  await shown(".ex-blank");
  assert.match(await text(".ex-insights"),/Address only/);
  await visit("/explore?address=invalid");
  await shown("main [role=alert]");
  await shot("invalid");
  await api("/api/explore?address=29790&addressName=Unrelated",409);
  await api("/api/explore?address=29790&addressUuid=vicmap-addr-50998190",404);
  await api("/api/explore/area?metric=constructor",400);
  await api("/api/explore/area?suburb=missing",404);
  console.log("Passed possible crossing, unclear width, missing data and invalid source cases.");
  await visit(district.replace("metric=strip","metric=solar"));
  await shown(".ex-comparison .ex-none a");
  assert.match(await text(".ex-comparison .ex-none a"),/Mooroolbark · Local/);
  await shot("local-link");
  await click(".ex-comparison .ex-none a");
  await shown(".ex-result");
  assert.equal(new URL(page.url()).searchParams.get("suburb"),"MOOROOLBARK");
  assert.match(await page.$eval(".ex-result",el=>el.href),/metric=solar/);
  const solarCsv = await file("addr-mooroolbark-solar.csv",()=>click(".ex-records button.ex-btn"));
  const solarRows = Number((await text(".ex-records h2 span")).replaceAll(",",""));
  assert(solarRows>15);
  assert.equal(solarCsv.trim().split("\r\n").length,solarRows+1);
  const firstSolar=await text(".ex-result span:first-child");
  const countSolar=await text(".ex-result b");
  await click(".ex-result");
  await property(firstSolar);
  assert.match(await text(".ex-from-area"),/Saved solar detections/);
  assert.equal(await text(".ex-from-area b"),countSolar);
  await click(".ex-from-area summary");
  await shown(".ex-from-area p");
  await shot("solar");
  await visit(street+"&metric=paths");
  await property("27 Cambridge Road");
  assert.match(await text(".ex-object-title"),/footpath/);
  await click(".ex-back");
  await page.waitForFunction(()=>document.querySelector(".ex-insights")?.innerText.includes("estimated strip"));
  console.log("Passed empty district to local results, full comparison CSV and selected measurement on the property.");
  await visit(district);
  await shown(".ex-comparison canvas");
  await shown(".ex-result");
  await shot("district");
  await click('.ex-area-map [aria-label="Zoom in"]');
  await shown('.ex-area-map canvas[data-zoomed="true"]');
  const dot=await page.$eval(".ex-map-dot",el=>{
    const box=el.getBoundingClientRect();
    return [box.left+box.width/2,box.top+box.height/2];
  });
  await page.mouse.click(...dot);
  await page.waitForFunction(()=>new URLSearchParams(location.search).has("pin"));
  await shot("district-zoom");
  await click('.ex-area-map [aria-label="Fit area"]');
  await shown('.ex-area-map canvas[data-zoomed="false"]');
  const all=await text(".ex-records h2");
  await click(".ex-hist button:first-child");
  await shown('.ex-hist button[aria-pressed="true"]');
  assert.notEqual(await text(".ex-records h2"),all);
  await click(".ex-comparison .ex-text");
  await page.waitForFunction(()=>!document.querySelector(".ex-hist [aria-pressed=true]"));
  await click(".ex-pager button:last-child");
  await page.waitForFunction(()=>location.search.includes("page=2"));
  const term='input[aria-label="Filter addresses"]';
  const start=Date.now();
  await page.type(term,"32 Sheldon");
  await page.waitForFunction(()=>document.querySelectorAll(".ex-result").length===1 &&
    document.querySelector(".ex-result")?.innerText.includes("32 Sheldon"));
  console.log("Typed and filtered a district of 10,352 addresses in",Date.now()-start,"ms.");
  await page.reload({waitUntil:"domcontentloaded"});
  await shown(".ex-result");
  assert.equal(await page.$eval(term,e=>e.value),"32 Sheldon");
  assert.equal(await count(".ex-result"),1);
  assert.match(await page.$eval(".ex-result",link=>link.href),/vicmap-addr-50998190/);
  await click(".ex-ways button");
  await property("32 Sheldon Avenue");
  const districtMap = new URL(await page.$eval('.address-top nav a[href^="/map"]',a=>a.href));
  const siteLink = new URL(await page.$eval('.ex-ways .ex-site-link',a=>a.href));
  assert.equal(siteLink.searchParams.get("view"),"sites");
  assert.equal(siteLink.searchParams.get("site"),"vicmap-addr-50998190");
  assert.equal(districtMap.pathname,"/map");
  assert.equal(districtMap.searchParams.get("addressUuid"),"vicmap-addr-50998190");
  assert.equal(new URL(page.url()).searchParams.get("addressUuid"),"vicmap-addr-50998190");
  await click(".ex-actions .ex-primary");
  await shown('dialog.studio[open] .studio-view[aria-busy="false"] canvas');
  await shot("studio");
  await page.keyboard.press("Escape");
  await page.waitForSelector("dialog.studio[open]",{hidden:true});
  await click('.ex-title a[href="/mooroolbark/map?pfi=50998190"]');
  await shown(".mb-map-layout a[href*='/explore?']");
  assert.match(await text(".mb-map-layout aside"),/32 SHELDON/i);
  await click(".mb-map-layout a[href*='/explore?']");
  await property("32 Sheldon Avenue");
  await addressInput("27 Cambridge");
  await property("27 Cambridge Road");
  await page.waitForFunction(uuid=>new URLSearchParams(location.search).get("addressUuid")===uuid,{},uuid);
  await addressInput("32 Sheldon");
  await property("32 Sheldon Avenue");
  console.log("Passed district comparison, filters, area to property to 3D, local and district search.");
  await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true,deviceScaleFactor:1});
  await visit(street);
  await property("27 Cambridge Road");
  await shown('.ex-plan[data-photo="true"]');
  await shot("phone");
  await selectLayer("Tree survey");
  await page.tap(".ex-tag");
  assert(await page.$eval(".ex-insights",el=>el.getBoundingClientRect().top<innerHeight-50));
  await visit(district);
  await shown(".ex-comparison canvas");
  await shot("phone-comparison");
  await page.setViewport({width:1380,height:970});
  await visit(map);
  await shown('input[name="nature_strip"]');
  await waitMap(false);
  await click('input[name="nature_strip"]');
  await waitMap(true);
  assert.equal(new URL(page.url()).searchParams.get("street"),"1");
  const streetLink = new URL(await page.$eval('input[name="nature_strip"]',el=>el.closest(".property-explore").querySelector("a").href));
  assert.equal(streetLink.pathname,"/explore");
  assert.equal(streetLink.searchParams.get("addressUuid"),uuid);
  assert.equal(streetLink.searchParams.get("layer"),"street");
  await shot("map-3d");
  await click('button[aria-label="Switch to 2D"]');
  await page.waitForFunction(()=>window.__addrMap?.getPitch()===0);
  await waitMap(true);
  const xy=await page.evaluate(()=>{
    const m=window.__addrMap, box=m.getCanvas().getBoundingClientRect();
    // An interior pixel of the visible strip should inspect this site, not a nearby pin.
    for(let y=100;y<box.height-100;y+=9) for(let x=80;x<box.width-80;x+=11) {
      const hits=m.queryRenderedFeatures([x,y],{layers:["selected-property-fill"]});
      if(hits.length===1 && hits[0].properties.role==="nature_strip" && hits[0].properties.part==="Frontage") return [box.left+x,box.top+y];
    }
  });
  assert(xy);
  await page.mouse.click(...xy);
  await shown('.maplibregl-popup-content a[href*="/explore?"]');
  assert.match(await text(".maplibregl-popup-content"),/26.5 m/);
  await shot("map-2d");
  await click('.maplibregl-popup-content a[href*="/explore?"]');
  await property("27 Cambridge Road");
  await click('.address-top nav a[href^="/map"]');
  await waitMap(true);
  assert(await page.$eval('input[name="nature_strip"]',el=>el.checked));
  await page.reload({waitUntil:"domcontentloaded"});
  await waitMap(true);
  await click('input[name="nature_strip"]');
  await waitMap(false);
  assert(!new URL(page.url()).searchParams.has("street"));
  assert.deepEqual(errors,[]);
  console.log("Passed phone layouts, 3D and 2D map visibility, popup, return link and reload.");
  // Start at the selected map record, then return without letting the
  // example address or a district record silently replace that selection.
  await click('.property-explore a[href*="view=design"]');
  await shown('main canvas[aria-label^="Interactive site"]');
  assert.match(await text(".address-top h1"),/27 Cambridge Road/);
  assert.equal(new URL(page.url()).searchParams.get("addressUuid"),uuid);
  await click('.address-top nav a[href^="/map"]');
  await waitMap(false);
  assert.equal(new URL(page.url()).searchParams.get("addressUuid"),uuid);
  console.log("Passed map to site design and back on the selected record.");
  await shown(".property-studies");
  const heatAvailable=!!await page.$('.property-studies a[href*="theme=heat"]');
  if (process.env.ADDR_EXPECT_HEAT==="1") assert(heatAvailable);
  for (const [route,result] of [
    ["tool=storms","[data-storm], main [role=alert]"],
    ...(heatAvailable ? [["theme=heat",'[data-heat-site="50999467"]']] : []),
    ["scenario=heat",'[data-hours="addedShade"]'],
    ["scenario=wind","[data-result=wind]"],
  ]) {
    await click('.property-studies a[href*="'+route+'"]');
    await shown(result);
    const params=new URL(page.url()).searchParams;
    assert.equal(params.get("addressUuid")??params.get("site"),uuid,route);
    if (route==="tool=storms") {
      assert.equal(params.get("through"),"8");
      if (await page.$("[data-storm]")) {
        assert.equal(await page.$eval('[aria-label="Select gauge hour"]',el=>el.value),"8");
        assert.match(await text("[data-storm]"),/41\.8 mm/);
      } else {
        assert.notEqual(process.env.ADDR_EXPECT_RAINFALL,"1");
        assert.match(await text("main [role=alert]"),/Recorded rain unavailable/);
      }
    }
    await page.goBack({waitUntil:"domcontentloaded"});
    await shown(".property-studies");
    assert.equal(new URL(page.url()).searchParams.get("addressUuid"),uuid);
  }
  console.log("Passed weather and shade links from the map and return to the selected property.");
  for (const start of ["map","home"]) {
    if (start==="home") await visit("/");
    await addressInput("32 Sheldon");
    await page.waitForFunction(()=>document.querySelector(".address-top h1")?.innerText.toUpperCase()==="32 SHELDON AVENUE"
      && document.querySelector(".property-estimates")?.textContent.includes("155.9 m²"));
    assert.equal(new URL(page.url()).pathname,"/map");
    assert.equal(new URL(page.url()).searchParams.get("addressUuid"),"vicmap-addr-50998190");
    await shown(".property-studies");
    assert(await page.$$eval(".property-studies a",links=>links.every(a=>{
      const q=new URL(a.href).searchParams;
      return (q.get("addressUuid")??q.get("site"))==="vicmap-addr-50998190";
    })));
    await waitMap(false);
  }
  console.log("Passed district-only search from the navigation map and landing page.");
  if (process.env.ADDR_EXPLORER_STUDY==="1") {
    await visit("/explore"+profile+"&layer=trees");
    await property("27 Cambridge Road");
    await click('a[href="/explore/study"]');
    await shown('a[href="/explore?address=29790&layer=trees"]');
    assert.match(await page.title(),/Tree height estimates in Mooroolbark/);
    await shot("study");
    await click('a[href="/explore?address=29790&layer=trees"]');
    await property("27 Cambridge Road");
    await shown('[aria-label="Height comparison"]');
    console.log("Passed round trip through the local tree height study.");
  }
  await page.setCacheEnabled(false);
  await page.setRequestInterception(true);
  page.on("request",request=>{
    if (request.url().includes("/api/scenes/image?")) void request.abort("failed");
    else void request.continue();
  });
  await visit(street);
  await property("27 Cambridge Road");
  await shown(".ex-notice");
  await page.waitForFunction(()=>document.querySelector(".ex-notice")?.textContent.includes("Photo unavailable"));
  assert.equal(await count('.ex-mark[data-kind="strip"]'),1,"offline plan retains the strip");
  await shot("photo-unavailable");
  await page.setViewport({width:360,height:800,isMobile:true,hasTouch:true,deviceScaleFactor:1});
  await property("27 Cambridge Road");
  await page.waitForFunction(()=>document.querySelector(".ex-notice")?.textContent.includes("Photo unavailable"));
  await shot("phone-unavailable");
  assert.deepEqual(errors,[]);
  console.log("Passed unavailable imagery fallback to the registered plan.");
} catch (error) {
  console.error("At",page.url(),await page.evaluate(()=>document.body?.innerText.slice(0,480)).catch(()=>""));
  await page.screenshot({ path:path.join(output,"explorer-failure.png") }).catch(()=>{});
  throw error;
} finally {
  await browser.close();
  rmSync(downloads,{recursive:true,force:true});
}
