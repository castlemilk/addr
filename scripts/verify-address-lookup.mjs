// Browser integration with the actual two registers. Only GETs, read-only
// GeoService calls and browser history are used. No CRM or review writes.
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const output = process.env.SHOT_DIR || path.join(tmpdir(),"addr-lookup");
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 120000;
const sheldon = "vicmap-addr-50998190";
const point = "-37.7899393918796, 145.325405757044";
const search = 'input[role="combobox"]';
const options = 'form[role="search"] [role="option"]';
const numbered = ".custom-address-marker[data-number]:not([inert])";
const browser = await puppeteer.launch({
  executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless:true, protocolTimeout:Math.max(timeout,180000),timeout,
  args:graphicsArgs(),
});
const page = await browser.newPage();
page.setDefaultTimeout(timeout);
mkdirSync(output,{recursive:true});
const errors=[];
const requests=[];
page.on("pageerror",error=>errors.push(error.message));
page.on("request",request=>requests.push(new URL(request.url()).pathname));
const shot=async name=>{
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),name+" horizontal overflow");
  await page.screenshot({path:path.join(output,name+".png")});
  console.log(name,new URL(page.url()).searchParams.get("addressUuid") ?? "point");
};
const urlId=()=>new URL(page.url()).searchParams.get("addressUuid");
const press=async key=>page.keyboard.press(key);
async function type(value) {
  await page.focus(search);
  await page.$eval(search,e=>e.select());
  await press("Backspace");
  if (value) await page.keyboard.sendCharacter(value);
  assert.equal(await page.$eval(search,e=>e.value),value);
}
const waitOption=async value=>page.waitForFunction((selector,value)=>
  Array.from(document.querySelectorAll(selector)).some(o=>o.textContent.toLowerCase().includes(value.toLowerCase())),{},options,value);
const status=async value=>page.waitForFunction(value=>document.querySelector('form[role="search"] [role="status"]')?.textContent.includes(value),{},value);
const heading=async title=>page.waitForFunction(title=>
  document.querySelector(".address-top h1, .property-title h1")?.textContent.toUpperCase()===title,{},title);
const property=async (title,id)=>{
  await heading(title);
  await page.waitForFunction(id=>{
    const map=window.__addrMap, layer=map?.getLayer("real-roof-3d")?.implementation;
    return map?.getLayer("selected-property-lines") && map.isSourceLoaded("selected-property-evidence") &&
      !map.isMoving() && layer?.selected?.address.uuid===id && layer.data?.captures.length &&
      layer.isVisible && !layer.computing && layer.output && layer.output===layer.installed &&
      !!document.querySelector(".property-estimates");
  },{},id);
};
const street=async active=>page.waitForFunction(active=>{
  const map=window.__addrMap;
  return map?.getLayer("selected-property-fill") && !map.isMoving() &&
    document.querySelector('input[name="nature_strip"]')?.checked===active &&
    map.queryRenderedFeatures({layers:["selected-property-fill"]}).some(f=>f.properties.role==="nature_strip")===active;
},{},active);

try {
  await page.setViewport({width:1440,height:900});
  // A submission that wins the race with hydration must keep the text and
  // both UUIDs. The same record links work with scripting turned off.
  await page.setJavaScriptEnabled(false);
  await page.goto(base,{waitUntil:"domcontentloaded"});
  await type("2 Newman Road");
  await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),press("Enter")]);
  assert.equal(new URL(page.url()).searchParams.get("q"),"2 Newman Road");
  const choices=await page.$$eval(options,rows=>rows.map(row=>[
    new URL(row.href).searchParams.get("addressUuid"),row.querySelector("[data-pin-position]")?.dataset.pinPosition,
  ]));
  assert.deepEqual(Object.fromEntries(choices),{"vicmap-addr-54164070":"inside","60aa7490-c2a0-4154-ab05-732cedc0a658":"outside"});
  await shot("lookup-before-scripts");
  await page.setJavaScriptEnabled(true);
  await page.reload({waitUntil:"networkidle2"});
  await waitOption("263.2 m outside");
  assert.equal(await page.$$eval(options,rows=>rows.length),2);
  assert(!requests.includes("/api/explore/search"),"Server results should not require another register lookup");
  await page.goto(base + "/?q=32+Sheldon+Ave",{waitUntil:"networkidle2"});
  await waitOption("3.8 m strip");
  assert.equal(await page.$eval(search,e=>e.value),"32 Sheldon Ave");
  assert.equal(new URL(page.url()).pathname,"/");
  await page.reload({waitUntil:"networkidle2"});
  await waitOption("32 SHELDON AVENUE");
  await page.waitForFunction(()=>document.querySelector('img[src*="property"]')?.naturalWidth);
  await page.click('form[role="search"] button[aria-label="Clear search"]');
  await page.click(search);
  await waitOption("32 Sheldon");
  assert.equal(await page.$$eval(options+" svg[data-preview=parcel]",nodes=>nodes.length),4);
  await shot("lookup-home");
  await type("Sheldon Ave");
  await waitOption("Sheldon Avenue");
  await shot("lookup-street");
  await type("27 Cambrdge");
  await press("Enter");
  await status("No exact match");
  assert.equal(new URL(page.url()).pathname,"/");
  await type("21 Sheldon");
  await press("Enter");
  await status("Several records");
  await waitOption("Vicmap 219082937");
  await waitOption("Vicmap 50998680");
  await waitOption("Shared lot outline");
  await waitOption("Local record");
  assert.equal(new URL(page.url()).pathname,"/");
  await shot("lookup-conflict");
  await type("32 Sheldon Ave");
  await waitOption("3.8 m strip");
  await shot("lookup-match");
  await press("Enter");
  await property("32 SHELDON AVENUE",sheldon);
  assert.equal(urlId(),sheldon);
  const briefLink='.property-explore a[href^="/brief?"]';
  await page.waitForSelector(briefLink,{visible:true});
  assert.equal(await page.$eval(briefLink,a=>a.getAttribute("href")),"/brief?place="+sheldon);
  const summary=await page.$eval(".property-estimates",el=>el.innerText);
  for (const value of ["155.9 m²","865 m²","3.8 m"]) assert(summary.includes(value),summary);
  assert(!requests.some(p=>p==="/api/address/enrichment" || p==="/api/scenes/house"));
  assert(!(await page.$eval(".address-actions",el=>el.textContent.includes("CRM"))));
  await page.waitForSelector(numbered,{visible:true});
  await page.waitForSelector(".nearby-addresses button");
  await shot("lookup-map");
  await page.click('input[name="nature_strip"]');
  await street(true);
  await shot("lookup-strip");
  const compare=new URL(await page.$eval(".address-index a",a=>a.href));
  assert.equal(compare.searchParams.get("addressUuid"),sheldon);
  assert.equal(compare.searchParams.get("metric"),"strip");
  assert.equal(compare.searchParams.get("suburb"),"MOOROOLBARK-VICMAP");
  await page.click(".property-check");
  await page.waitForSelector("dialog.studio[open] .studio-trace");
  await page.waitForSelector('dialog.studio[open] .studio-view[aria-busy="false"]');
  assert(!(new URL(await page.$eval(".studio-source-link",a=>a.href))).searchParams.has("address"));
  await shot("lookup-district-photo");
  await press("Escape");
  await page.waitForSelector("dialog.studio[open]",{hidden:true});
  const share=page.url();
  await page.reload({waitUntil:"domcontentloaded"});
  await property("32 SHELDON AVENUE",sheldon);
  await street(true);
  assert.equal(page.url(),share);
  await page.waitForSelector(numbered,{visible:true});
  const labels=await page.$$eval(numbered,els=>els.map(b=>b.dataset.number));
  console.log("Visible numbered markers",labels.join(" "));
  const adjacent=numbered+'[data-number="30"]';
  await page.waitForSelector(adjacent,{visible:true});
  const adjacentUuid=await page.$eval(adjacent,el=>el.dataset.uuid);
  await page.click(adjacent);
  await heading("30 SHELDON AVENUE");
  assert.equal(urlId(),adjacentUuid);
  await shot("lookup-neighbour");
  await page.goBack({waitUntil:"domcontentloaded"});
  await property("32 SHELDON AVENUE",sheldon);
  await street(true);
  await page.goForward({waitUntil:"domcontentloaded"});
  await heading("30 SHELDON AVENUE");
  assert.equal(urlId(),adjacentUuid);
  await type(point);
  await press("Enter");
  await property("32 SHELDON AVENUE",sheldon);
  assert.equal(urlId(),null,"coordinate URLs remain points");
  assert.match(await page.$eval('[aria-label="Selected address"]',e=>e.innerText),/Vicmap address 50998190/);
  await shot("lookup-coordinates");
  await type("21 Sheldon Avenue");
  await waitOption("Vicmap 219082937");
  await press("Enter");
  assert.equal(urlId(),null);
  await press("ArrowDown");
  await press("Enter");
  await heading("21 SHELDON AVENUE");
  assert.equal(urlId(),"vicmap-addr-50998680");
  assert(!(await page.$(".property-estimates") && (await page.$eval(".property-estimates",el=>el.innerText)).includes("Roof footprint")));
  const sharedMarker='.custom-address-marker[data-uuid="vicmap-addr-50998680"][data-shared]:not([inert])';
  await page.waitForFunction(()=>window.__addrMap && !window.__addrMap.isMoving());
  await page.waitForSelector(sharedMarker,{visible:true});
  await page.click(sharedMarker);
  await page.waitForSelector(".nearby-choices[open],.pin-addresses");
  if (await page.$(".nearby-choices[open]")) {
    const choice=await page.waitForSelector(".nearby-choices[open] li button");
    assert.match(await choice.evaluate(el=>el.textContent),/21 SHELDON AVENUE.*Vicmap/);
    await choice.click();
  }
  await page.waitForSelector(".pin-addresses");
  const pin=await page.$eval(".pin-addresses",el=>el.innerText);
  assert(pin.includes("Vicmap 50998680") && pin.includes("Vicmap 219082937") && pin.includes("21A"),pin);
  await shot("lookup-shared");
  await type("188–190 Hull Rd");
  await press("Enter");
  await heading("188-190 HULL ROAD");
  console.log("Selected number range",urlId());
  await type("1309/241 Harbour");
  await press("Enter");
  await heading("UNIT 1309 241 HARBOUR ESPLANADE");
  const unit=urlId();
  assert(unit);
  await page.reload({waitUntil:"domcontentloaded"});
  await heading("UNIT 1309 241 HARBOUR ESPLANADE");
  assert.equal(urlId(),unit);
  console.log("Restored Docklands unit",unit);
  await type("-37.8, 190");
  await status("valid latitude");
  await type("ZZZghost");
  await status("No matches");
  await shot("lookup-empty");
  assert.equal(urlId(),unit);
  // All three lookup paths failing must leave this address in place.
  await page.setRequestInterception(true);
  const outage=request=>{
    const name=new URL(request.url()).pathname;
    if (["/api/search","/api/explore/search","/geo.v1.GeoService/Search"].includes(name)) void request.abort("failed");
    else void request.continue();
  };
  page.on("request",outage);
  await type("32 Sheldon Ave");
  await status("Search is unavailable");
  assert.equal(urlId(),unit);
  await shot("lookup-outage");
  await page.setRequestInterception(false);
  page.off("request",outage);
  await press("Enter");
  await waitOption("32 SHELDON");
  await press("Escape");
  await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true,deviceScaleFactor:1});
  await page.goto(base,{waitUntil:"networkidle2"});
  await page.waitForSelector(search);
  await page.tap(search);
  await waitOption("32 Sheldon");
  await shot("lookup-phone");
  await type("32 Sheldon");
  await waitOption("32 Sheldon");
  await page.tap(options);
  await property("32 SHELDON AVENUE",sheldon);
  await shot("lookup-phone-map");
  assert.match(await page.$eval(".address-handle",e=>e.textContent),/Roof 155\.9 m², Lot 865 m², Strip 3\.8 m/);
  await page.tap(".address-handle");
  await page.waitForSelector('.address-handle[aria-expanded="true"]');
  await shot("lookup-phone-panel");
  assert.deepEqual(errors,[]);
  console.log("Passed two-register search, coordinates, ambiguity, clicked pins, history, empty results, district evidence and phone lookup.");
} catch (error) {
  console.error(page.url(),errors,await page.evaluate(()=>({
    status:document.querySelector("form[role=search] [role=status]")?.innerText,
    title:document.querySelector(".address-top h1, .property-title h1")?.textContent,
    selected:window.__addrMap?.getLayer("real-roof-3d")?.implementation?.selected?.address,
    first:document.querySelector("[role=option]")?.innerText,
  })).catch(()=>null));
  await page.screenshot({path:path.join(output,"lookup-failed.png")}).catch(()=>{});
  throw error;
} finally { await browser.close(); }
