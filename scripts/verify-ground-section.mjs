// Real address search, exports, 3D overlay and failure paths. No scene or
// address writes. Use the normal local public district with Vicmap Transport.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";
import { browserDownloads } from "./browser-downloads.mjs";

const origin=process.env.APP_URL || "http://127.0.0.1:3008";
const output=process.env.SHOT_DIR || path.join(tmpdir(),"addr-ground-section");
const timeout=Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 75000;
const uuid="32db808e-1bd3-454c-a020-8512ee05b6e5";
const base="/explore?address=29790&addressUuid="+uuid+"&layer=elevation";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  args:graphicsArgs("hardware"),headless:true,timeout,protocolTimeout:Math.max(timeout,180000)});
const page=await browser.newPage();
page.setDefaultTimeout(timeout);
mkdirSync(output,{recursive:true});
const folder=mkdtempSync(path.join(tmpdir(),"addr-section-"));
const save=await browserDownloads(browser,folder,timeout);
const errors=[],requests=[];
page.on("pageerror",e=>errors.push(e.message));
page.on("request",r=>{
  if(new URL(r.url()).pathname.endsWith("/ground-section"))requests.push(r.url());
});
const go=p=>page.goto(origin+p,{waitUntil:"domcontentloaded"});
const params=()=>new URL(page.url()).searchParams;
const query=(key,value)=>page.waitForFunction((k,v)=>new URL(location.href).searchParams.get(k)===v,{},key,String(value));
const wait=s=>page.waitForSelector(s,{visible:true});
const has=(s,t)=>page.waitForFunction((s,t)=>document.querySelector(s)?.textContent.includes(t),{},s,t);
const paint=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const click=async s=>{
  const node=await wait(s);
  await node.evaluate(el=>el.scrollIntoView({block:"center",behavior:"instant"}));
  await node.click();
  await paint();
};
const button=async (s,t)=>{
  const handle=await page.waitForFunction((s,t)=>[...document.querySelectorAll(s)].find(el=>
    el.innerText.trim()===t && el.getClientRects().length),{},s,t);
  await handle.evaluate(el=>el.scrollIntoView({block:"center",behavior:"instant"}));
  await handle.asElement().click();
  await handle.dispose();
  await paint();
};
const shot=async (name,s)=>{
  if(s)await page.$eval(s,el=>el.scrollIntoView({block:"start",behavior:"instant"}));
  await paint();
  const overflow=await page.evaluate(()=>[document.documentElement,...document.querySelectorAll(".gs,.gs-details,.gs-profile,.gs-flow")]
    .filter(n=>n.clientWidth && n.scrollWidth>n.clientWidth+1).map(n=>[n.className,n.clientWidth,n.scrollWidth]));
  assert.deepEqual(overflow,[],name+" overflows the screen "+JSON.stringify(overflow));
  await page.screenshot({path:path.join(output,"ground-"+name+".png")});
};
async function search(text,selectByClick=false) {
  const s='input[role="combobox"]';
  await wait(s);
  await page.$eval(s,el=>{el.focus();el.select();});
  await page.keyboard.press("Backspace");
  await page.keyboard.sendCharacter(text);
  const match=await page.waitForFunction(t=>[...document.querySelectorAll('form[role="search"] [role="option"]')].find(el=>
    el.textContent.toLowerCase().includes(t.toLowerCase())),{},text);
  if(selectByClick)await match.asElement().click();
  else await page.keyboard.press("Enter");
  await match.dispose();
}
const section='.gs-switches label:first-child input';
const runoff='.gs-switches label:last-child input';
const chart='.gs-chart [role="slider"]';
const along='.gs-along input';
const action='.gs-panel header a';
async function inspectExplorer() {
  await page.setViewport({width:1440,height:992});
  await go("/explore?address=28374");
  await has(".address-top h1","34 Kipling");
  await search("27 Cambridge");
  await has(".address-top h1","27 Cambridge Road");
  await query("addressUuid",uuid);
  assert.equal(requests.length,0);
  await button(".ex-tabs button","Street & runoff");
  await has(".gs-profile h3","2.0 m fall");
  await has(".gs-readout","102.9 m AHD");
  await has(".gs-stops","Mapped trail");
  assert.equal(await page.$eval(action,e=>getComputedStyle(e).color!==getComputedStyle(e).backgroundColor),true);
  await shot("section",".ex-tabs");
  const loaded=requests.length;
  await click(".gs-stops button:first-of-type");
  await query("groundSample",0);
  await has(".gs-readout","104.9 m AHD");
  await page.$eval(chart,el=>el.focus());
  await page.keyboard.press("End");
  await has(".gs-readout","Far boundary");
  await has(".gs-readout","68.5 m");
  await click(runoff);
  await has(".gs-flow h3","7,000 L");
  await has(".gs-sensitivity summary","6,480–7,000 L");
  await has(".gs-sensitivity","648–700 m²");
  await click('button[aria-label="Next entry"]');
  await page.waitForFunction(()=>document.querySelector(".gs-select select").selectedIndex===1);
  const id=params().get("entry");
  assert(id && params().get("groundVersion")?.length===24);
  assert.equal(requests.length,loaded,"Changing the selected path, sample or layer should not re-read the ground");
  await page.focus(along);
  await page.keyboard.press("ArrowRight");
  await query("alongPercent",51);
  await has(".gs-street","51%");
  assert.equal(params().has("groundSample"),false);
  assert.equal(params().get("entry"),id);
  await page.$eval(".gs-flow input",el=>{el.focus();el.select();});
  await page.keyboard.sendCharacter("0");
  await click(".gs-flow form button");
  await has(".gs-flow h3","Dry terrain paths");
  await has(".gs-sensitivity summary","648–700 m²");
  await query("excessMm",0);
  await page.reload({waitUntil:"domcontentloaded"});
  await has(".gs-flow h3","Dry terrain paths");
  await has(".gs-street","51%");
  assert.equal(await page.$eval(".gs-select select",e=>e.selectedIndex),1);
  await click(".ex-access>summary");
  await button(".ex-access button","MCP");
  const tool=JSON.parse(await page.$eval(".ex-access code",n=>n.textContent));
  assert.equal(tool.name,"get_ground_section");
  assert.deepEqual(tool.arguments,{key:uuid,include_map:true,frontage:1,along_percent:51,excess_mm:0,margin_m:40,version:params().get("groundVersion")});
  const download=(suffix,t)=>save("addr-"+uuid+suffix,()=>button(".gs-export button",t));
  const csv=await download("-section.csv","Profile CSV");
  const geo=JSON.parse(await download("-ground.geojson","Visible layers · GeoJSON"));
  const report=JSON.parse(await download("-ground.json","Full data · JSON"));
  assert.equal(csv.trim().split("\r\n").length,report.section.samples.length+1);
  assert(csv.includes("Road centreline") && csv.includes("Mapped trail"));
  assert.equal(geo.version,report.version);
  assert.equal(geo.features.filter(f=>f.properties.kind==="route").length,report.runoff.entries.length);
  for(const {properties:p} of geo.features) {
    if(["route","entry","source","cutoff","upstream"].includes(p.kind))assert.equal(report.runoff.entries[p.rank-1].id,p.id);
  }
  assert.equal(geo.features.filter(f=>f.properties.kind==="sample").length,report.section.samples.length);
  assert.equal(report.runoff.incomingL,0);
  assert.equal(report.runoff.contributingM2,700);
  assert.equal(report.alongPercent,51);
  await click(section);
  await page.waitForSelector(chart,{hidden:true});
  await shot("routes",".gs-panel");
  await click(section);
  await wait(chart);
  await click(".gs-stops button:first-of-type");
  await query("groundSample",0);
  console.log("Street search, matched transect, chart, dry case, reload, pinned MCP parameters and three downloads passed.");
  await click(action);
  return {report,id};
}

async function mapReady() {
  await page.waitForFunction(()=>{
    const m=window.__addrMap,roof=m?.getLayer("real-roof-3d")?.implementation;
    return m?.getLayer("ground-entries") && m.isSourceLoaded("property-ground-section") && !m.isMoving() &&
      m.getPitch()>0 && m.getTerrain()?.exaggeration===1 && roof?.installedGround && !roof.computing &&
      document.querySelector(".map-stage")?.dataset.terrain==="ready" &&
      document.querySelector(".gs-map circle")?.getAttribute("cx");
  });
}
async function inspectMap({report,id}) {
  await mapReady();
  assert.equal(params().get("entry"),id);
  assert.equal(params().get("groundSample"),"0");
  await has(".gs-map","0.0 m · 104.9 m AHD");
  await has(".gs-map","Path 2 · 0 L");
  await shot("map",".gs-compact");
  const alignment=async ()=>page.evaluate(({point,entry})=>{
    const m=window.__addrMap;
    const distance=(kind,coord)=>{
      const p=m.project([coord.lon,coord.lat]);
      const q=document.querySelector('.gs-map [data-line="'+kind+'"] circle');
      return Math.hypot(p.x-q.cx.baseVal.value,p.y-q.cy.baseVal.value);
    };
    return [distance("section",point),distance("runoff",entry)];
  },{point:report.section.samples[0],entry:report.runoff.entries.find(e=>String(e.id)===id).entry});
  assert((await alignment()).every(d=>d<.6));
  await click('button[aria-label="Switch to 2D"]');
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return m.getPitch()===0 && !m.isMoving() && m.getLayer("ground-entries") && m.isSourceLoaded("property-ground-section");
  });
  await paint();
  assert((await alignment()).every(d=>d<.6),"Plan view must preserve both projected markers");
  await shot("map-flat");
  const pick=async point=>{
    const pos=await page.evaluate(p=>{
      const m=window.__addrMap,q=m.project([p.lon,p.lat]),b=m.getCanvas().getBoundingClientRect();
      return [b.x+q.x,b.y+q.y];
    },point);
    await page.mouse.click(...pos);
  };
  await pick(report.runoff.entries[0].entry);
  await query("entry",report.runoff.entries[0].id);
  await has(".gs-map","Path 1 · 0 L");
  await pick(report.runoff.entries[1].entry);
  await query("entry",id);
  await click('button[aria-label="Switch to 3D"]');
  await mapReady();
  await paint();
  assert((await alignment()).every(d=>d<.6),"3D view must preserve both projected markers");
  await page.evaluate(()=>window.__addrMap.jumpTo({bearing:26,pitch:39}));
  await paint();
  assert((await alignment()).every(d=>d<.6),"Camera change must preserve both projected markers");
  const index=report.section.marks.find(m=>m.kind==="building").sample;
  await pick(report.section.samples[index]);
  await query("groundSample",index);
  await has(".gs-readout","Building footprint");
  assert.equal(params().get("addressUuid"),uuid);
  const camera=()=>page.evaluate(()=>{
    const m=window.__addrMap;
    return [...m.getCenter().toArray(),m.getBearing(),m.getPitch(),m.getZoom()];
  });
  const before=await camera();
  await page.$eval(".gs-flow input",el=>{el.focus();el.select();});
  await page.keyboard.sendCharacter("5");
  await click(".gs-flow form button");
  await has(".gs-flow h3","3,500 L");
  await has(".gs-sensitivity summary","3,240–3,500 L");
  await has(".gs-map","Path 2 · 320 L");
  await mapReady();
  const after=await camera();
  assert(after.every((v,i)=>Math.abs(v-before[i])<1e-6),"Applying water must preserve the camera");
  assert.equal(params().get("entry"),id);
  assert.equal(params().get("groundSample"),String(index));
  await click(section);
  await page.waitForSelector('.gs-map [data-line="section"]',{hidden:true});
  await wait('.gs-map [data-line="runoff"]');
  await click(runoff);
  await page.waitForFunction(()=>!document.querySelector(".gs-map") && !window.__addrMap.getSource("property-ground-section"));
  assert.equal(params().has("groundVersion"),false);
  await click(section);
  await has(".gs-readout","102.9 m AHD");
  await click(runoff);
  await has(".gs-flow h3","7,000 L");
  await click('button[aria-label="Next entry"]');
  await query("entry",id);
  await page.reload({waitUntil:"domcontentloaded"});
  await mapReady();
  await has(".gs-map","Path 2 · 640 L");
  await shot("map-reload",".gs-compact");
  await click('button[aria-label="Switch to dark map"]');
  await click(".gs-sensitivity summary");
  await wait(".gs-sensitivity table");
  await shot("map-dark",".gs-flow");
  await search("16 Cambridge Road",true);
  await query("address",30288);
  await has(".gs-flow h3","19,880 L");
  for(const k of ["entry","groundVersion","groundSample","frontage","alongPercent","marginM","excessMm","upstream"]) {
    assert(!params().has(k),"Unexpected setting on a new address: "+k);
  }
  assert.equal(params().get("section"),"1");
  assert.equal(params().get("runoff"),"1");
  await page.goBack({waitUntil:"domcontentloaded"});
  await has(".gs-map","Path 2 · 640 L");
  await mapReady();
  assert.equal(params().get("addressUuid"),uuid);
  assert.equal(params().get("entry"),id);
  await click(".gs-compact>a");
  await has(".gs-flow h3","7,000 L");
  assert.equal(params().get("entry"),id);
  console.log("2D and 3D terrain, projected markers, path and roof picks, camera, switches, reload, map search and history passed.");
}

async function partialAndMissing() {
  await go("/explore?address=28374&layer=elevation&section=1&runoff=1&frontage=1");
  await has(".gs-profile","misses the mapped building");
  await has(".gs-details","continuous terrain");
  await page.select(".gs-street select","2");
  await query("frontage",2);
  await has(".gs-profile h3","to the building");
  await shot("corner",".gs-panel");
  await go("/explore?address=15912&layer=elevation&section=1&runoff=1");
  await has(".gs-message","No supported street frontage");
  await wait(".gs-flow");
  await shot("no-frontage",".gs-panel");
  await has(".gs-flow","prevent an 80 m comparison");
  await go("/explore?address=15912&layer=elevation&runoff=1&marginM=80");
  await has(".gs-message","80 m of surrounding ground");
  await click(".gs-message button");
  await has(".gs-flow","1,180 m²");
  await go("/explore?address=30288&layer=elevation&runoff=1");
  await has(".gs-flow h3","19,880 L");
  await has(".gs-message","Study edge reached");
  await click(".gs-upstream input");
  await has(".gs-upstream","188 m²");
  await has(".gs-flow h3","21,760 L");
  await wait('[data-flow="upstream"]');
  await query("upstream",1);
  await page.reload({waitUntil:"domcontentloaded"});
  await has(".gs-upstream","188 m²");
  await shot("upstream",".gs-panel");
  await click(".gs-upstream input");
  await has(".gs-flow h3","19,880 L");
  assert(!params().has("upstream"));
  assert(!await page.$('[data-flow="upstream"]'));
  await click('button[aria-label="Next entry"]');
  await click(".gs-windows button:last-child");
  await has(".gs-flow h3","21,760 L");
  assert.equal(params().has("entry"),false);
  await query("marginM",80);
  await shot("wide",".gs-panel");
  await page.reload({waitUntil:"domcontentloaded"});
  await has(".gs-flow h3","21,760 L");
  await click(".gs-windows button:first-child");
  await has(".gs-flow h3","19,880 L");
  await go("/explore?address=10290&layer=elevation&runoff=1");
  await has(".gs-flow h3","No paths enter");
  await has(".gs-flow","cannot rule out flooding");
  await has(".gs-sensitivity summary","0 L at all four grid positions");
  assert(!await page.$(".gs-select"));
  await click(".gs-counts summary");
  await shot("empty",".gs-panel");
  await go("/explore?address=10003&layer=elevation&runoff=1");
  await wait(".gs-key i[data-kind=cutoff]");
  const morack=await fetch(origin+"/api/v1/properties/10003/ground-section").then(r=>r.json());
  const tied=morack.runoff.entries.findIndex(e=>e.stop==="tie" && e.atEdge);
  assert(tied>=0);
  await wait(".gs-select select");
  await page.select(".gs-select select",String(tied));
  await has(".gs-route","Equal slopes");
  await query("entry",morack.runoff.entries[tied].id);
  await shot("cutoff",".gs-panel");
  await go("/explore?address=30839&layer=elevation&runoff=1");
  await has(".gs-flow h3","14,320 L");
  await has(".gs-sensitivity summary","14,320–34,680 L");
  await click(".gs-sensitivity summary");
  assert.deepEqual(await page.$$eval(".gs-sensitivity tbody tr",rows=>rows.map(row=>row.lastChild.textContent)),
    ["14,320 L","34,680 L","28,440 L","14,320 L"]);
  await shot("sensitive",".gs-panel");
  await go(base+"&section=1&groundVersion="+"0".repeat(24));
  await wait(".gs-status[role=alert]");
  assert(!await page.$(".gs-plan"));
  await shot("stale",".gs-panel");
  await button(".gs-status button","Reset selection");
  await wait(chart);
  await click(section);
  await has(".gs-status","Select Street section or Runoff");
  assert(!await page.$(".gs-plan"));
  await click(runoff);
  await has(".gs-flow h3","7,000 L");
  await search("34 Kipling");
  await has(".address-top h1","34 Kipling");
  assert(!await page.$(".gs-map,.gs-flow,.gs-plan"));
  assert.equal(params().has("groundVersion"),false);
  assert.equal(params().has("runoff"),false);
  console.log("Corner frontages, gaps, wider windows, empty grid, ties, stale release and address change passed.");
}

async function interruptedRequest() {
  // Delay only this app's first request. Leave the address, terrain and
  // retry connected to the actual local service.
  let intercepted;
  const isSection=request=>{
    const target=new URL(request.url());
    return target.origin===new URL(origin).origin && target.pathname.endsWith("/ground-section");
  };
  const hold=request=>{
    if(!intercepted && isSection(request)) {
      intercepted=request;
    } else void request.continue();
  };
  await page.setRequestInterception(true);
  page.on("request",hold);
  try {
    // The pending label may paint before the effect dispatches the request.
    await Promise.all([page.waitForRequest(isSection),go(base+"&section=1&runoff=1")]);
    await has(".gs-status","Reading the lot");
    await shot("pending",".gs-panel");
    assert(intercepted && !await page.$(".gs-plan,.gs-export"));
    await intercepted.respond({status:503,contentType:"application/json",body:"{}"});
    await wait(".gs-status[role=alert]");
    assert(!await page.$(".gs-plan,.gs-export"));
    await shot("unavailable",".gs-panel");
    await button(".gs-status button","Try again");
    await has(".gs-profile h3","2.0 m fall");
    await has(".gs-flow h3","7,000 L");
    await wait(".gs-export");
    console.log("Slow ground response, service outage, no stale exports and same-address recovery passed.");
  } finally {
    if(intercepted && !intercepted.isInterceptResolutionHandled())await intercepted.continue();
    page.off("request",hold);
    await page.setRequestInterception(false);
  }
}

async function phone() {
  for(const width of [320,390,768]) {
    await page.setViewport({width,height:844,hasTouch:true,isMobile:true,deviceScaleFactor:1});
    await go(base+"&section=1&runoff=1");
    await wait(chart);
    await shot(width+"-plan",".gs-panel");
    await page.tap(".gs-links button:last-child");
    await page.waitForFunction(()=>document.activeElement?.matches(".gs-select select"));
    await shot(width+"-profile",".gs-profile");
    await shot(width+"-runoff",".gs-flow");
    await page.tap(".gs-sensitivity summary");
    await wait(".gs-sensitivity table");
    await shot(width+"-shifts",".gs-flow");
    await page.tap(".gs-sensitivity summary");
    await page.tap('[aria-label="Next entry"]');
    await page.waitForFunction(()=>document.querySelector(".gs-select select")?.selectedIndex===1);
    if(width!==390)continue;
    await page.tap(action);
    await mapReady();
    await shot("phone-map");
    await page.tap('.address-handle[aria-expanded="false"]');
    await wait(".gs-compact");
    await shot("phone-controls",".gs-compact");
    await page.tap(section);
    await page.waitForSelector('.gs-map [data-line="section"]',{hidden:true});
    await has(".gs-map","Path 2");
  }
  console.log("Responsive plans and 3D touch controls passed.");
}

try {
  const selected=await inspectExplorer();
  await inspectMap(selected);
  await partialAndMissing();
  await interruptedRequest();
  await phone();
  assert.deepEqual(errors,[]);
} catch(error) {
  console.error(error.message,page.url(),errors);
  console.error(await page.evaluate(()=>document.body.innerText.slice(0,950)).catch(()=>""));
  await page.screenshot({path:path.join(output,"ground-error.png")}).catch(()=>{});
  throw error;
} finally {
  await browser.close();
  rmSync(folder,{recursive:true,force:true});
}
