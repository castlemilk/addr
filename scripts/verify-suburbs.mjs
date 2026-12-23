// Read-only end-to-end check. Storage and downloaded reports live in a fresh
// temporary browser profile. No shared CRM writes or fixture transactions.
import assert from "node:assert/strict";
import { mkdtemp,mkdir,readdir,readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { setTimeout as wait } from "node:timers/promises";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const base=process.env.APP_URL||"http://127.0.0.1:3008";
const out=process.env.SHOT_DIR||await mkdtemp(path.join(tmpdir(),"addr-suburbs-"));
await mkdir(out,{recursive:true});
const download=await mkdtemp(path.join(out,"downloads-"));
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  args:graphicsArgs(),headless:true,timeout:90000,protocolTimeout:180000});
const page=await browser.newPage();
const cdp=await page.createCDPSession();
await cdp.send("Page.setDownloadBehavior",{behavior:"allow",downloadPath:download});
const errors=[];
page.setDefaultTimeout(60000);
page.on("pageerror",err=>errors.push(err.message));
const local="32db808e-1bd3-454c-a020-8512ee05b6e5",unit="5d231741-7bdc-40ae-9645-de8db2bb10e8";
const target=".su-property-list [data-uuid='"+local+"']";
const choose=async(selector,text)=>{
  const found=await page.waitForFunction((selector,text)=>[...document.querySelectorAll(selector)].find(el=>el.innerText.includes(text)&&!el.disabled),{},selector,text);
  await found.asElement().click();
};
const visible=async text=>page.waitForFunction(v=>document.body.innerText.includes(v),{},text);
const ready=async selector=>page.waitForSelector(selector,{visible:true});
const goto=async url=>{const r=await page.goto(base+url,{waitUntil:"domcontentloaded"});assert.equal(r?.status(),200);};
const width=async w=>page.setViewport({width:w,height:w>800?940:844,deviceScaleFactor:1});
const changed=async(key,value)=>page.waitForFunction((k,v)=>new URLSearchParams(location.search).get(k)===v,{},key,value);
async function clickMap(selector,lat,lon) {
  // Translate the geographic fixture with the public Leaflet view in the URL.
  // A real pointer event exercises the rendered shapes and hit testing.
  const [y,x,z]=new URL(page.url()).searchParams.get("map").split(",").map(Number);
  const project=v=>Math.asinh(Math.tan(v*Math.PI/180));
  const scale=256*2**z;
  const {left,top}=await page.$eval(selector+" .su-surface",e=>{
    e.scrollIntoView({block:"center",behavior:"instant"});
    const b=e.getBoundingClientRect();
    return {left:b.left+b.width/2,top:b.top+b.height/2};
  });
  const px=left+(lon-x)*scale/360,py=top-(project(lat)-project(y))*scale/(2*Math.PI);
  await page.mouse.move(px,py);
  await ready(selector+" .su-tooltip");
  await page.mouse.click(px,py);
}
async function shot(name,selector) {
  if (selector) await page.$eval(selector,e=>e.scrollIntoView({block:"start"}));
  await page.evaluate(()=>document.fonts.ready);
  await page.addStyleTag({content:"nextjs-portal{display:none}"});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
  assert.ok(overflow<=1,name+" overflows by "+overflow);
  await page.screenshot({path:path.join(out,name+".png")});
}
async function verifyFailures() {
  // Intercept only this isolated tab. The servers keep their real release and
  // all other readers continue without outages or deliberately stale data.
  let outage="part";
  const cancelled=Promise.withResolvers();
  const delayed=[];
  const isOld=url=>url.pathname==="/api/suburbs/map" && url.searchParams.get("q")==="Rich";
  await page.setCacheEnabled(false);
  await page.setRequestInterception(true);
  page.on("requestfailed",req=>{
    if (isOld(new URL(req.url())) && req.failure()?.errorText.includes("ABORTED")) cancelled.resolve(true);
  });
  page.on("request",req=>{
    const url=new URL(req.url());
    if (isOld(url)) {delayed.push(req);return;}
    const {pathname,searchParams}=url;
    if ((outage==="part" && pathname==="/api/suburbs/map" && searchParams.get("part")==="VIC") ||
        (outage==="boundary" && pathname==="/api/v1/suburbs/21755/boundary") ||
        (outage==="stale" && pathname==="/api/v1/suburbs/21755/properties") ||
        (outage==="benchmark" && pathname==="/api/v1/suburbs/21755" && searchParams.has("version")) ||
        (outage==="shortlist" && pathname.endsWith("/valuation") && searchParams.has("version")) ||
        (outage==="report" && pathname==="/api/explore" && searchParams.has("studio"))) {
      const expired=["stale","benchmark","shortlist"].includes(outage);
      return req.respond({status:expired?422:503,contentType:"application/json",
        body:JSON.stringify({message:expired ? "The suburb release changed. Reload to start a new selection." : "internal-only-fixture"})});
    }
    return req.continue();
  });
  await width(1366);
  await goto("/suburbs/vic");
  await changed("state","VIC");
  await visible("Boundary layer unavailable.");
  await visible("2,944 localities");
  await shot("layer-failure");
  outage="";
  await choose(".su-atlas .su-fail button","Try again");
  await page.waitForFunction(()=>!document.querySelector(".su-progress"));
  const input='input[aria-label="Search suburbs"]';
  const held=page.waitForRequest(r=>isOld(new URL(r.url())));
  await page.type(input,"Rich");
  await held;
  await visible("Updating map…");
  await shot("layer-loading");
  await page.$eval(input,e=>e.select());
  await page.keyboard.sendCharacter("3138");
  await visible("1 locality");
  await page.waitForFunction(()=>!document.querySelector(".su-progress"));
  await Promise.all(delayed.map(req=>req.continue().catch(()=>{})));
  // Production pages also prefetch links. Wait only for the superseded
  // map request to be aborted and for the replacement result to be visible.
  assert.ok(await Promise.race([cancelled.promise,wait(10000,false,{ref:false})]),"The superseded map read was not cancelled");
  assert.equal(await page.$$eval(".su-row",rows=>rows.length),1);
  await ready('.su-row a[href*="/suburbs/vic/mooroolbark"]');
  outage="boundary";
  await goto("/suburbs/vic/mooroolbark");
  await ready(".su-overview-map .su-fail");
  await ready(".su-property-map .su-fail");
  assert.ok(!await page.evaluate(()=>/Loading boundary|internal-only-fixture/.test(document.body.innerText)));
  outage="";
  await choose(".su-overview-map .su-fail button","Try again");
  await ready(".su-overview-map .su-local-name");
  await page.waitForSelector(".su-property-map .su-fail",{hidden:true});
  outage="stale";
  await goto("/suburbs/vic/mooroolbark?selected="+local+"#properties");
  await visible("The suburb release changed.");
  outage="";
  await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),choose(".su-property-list .su-fail button","Reload")]);
  await ready(target+'[aria-pressed="true"]');
  await page.waitForFunction(()=>Number(new URL(location.href).searchParams.get("map")?.split(",")[2])>=18);
  await width(390);
  outage="report";
  await goto("/reports/"+local);
  await visible("Property map unavailable.");
  await visible("Valuation unavailable");
  await shot("report-retry");
  outage="";
  await choose(".su-report [role=alert] button","Try again");
  await ready('.su-inspect .ex-plan[data-photo="true"]');
  outage="benchmark";
  await goto("/reports/"+local);
  await visible("The suburb release changed.");
  assert.ok(await page.$eval(".su-report .su-title .su-primary",button=>button.disabled),"A stale report was downloadable");
  outage="";
  await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),choose(".su-report .su-fail button","Reload")]);
  await ready(".su-benchmarks");
  await ready(".su-report .su-title .su-primary:not(:disabled)");
  outage="shortlist";
  await goto("/reports");
  await visible("The suburb release changed.");
  assert.equal(await page.$(".su-compare-table"),null,"Cannot compare different releases");
  outage="";
  await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),choose(".su-shortlist .su-fail button","Reload")]);
  await ready(".su-compare-table");
  console.log("Verified failed layers, cancelled map requests and recovery from stale parcels, reports and comparisons.");
}
try {
  await width(1366);
  const search='input[role="combobox"]';
  const options='form[role="search"] a[role="option"]';
  await goto("/?q=Victoria");
  const state=options+'[href="/suburbs?state=VIC"]';
  await ready(state);
  await page.click(state);
  await visible("2,944 localities");
  await changed("state","VIC");
  await goto("/?q=3138%20Mooroolbark");
  await ready(options+'[href="/suburbs/vic/mooroolbark"]');
  await goto("/?q=Richmond");
  await visible("Choose a locality by state or postcode.");
  await ready(options+'[href="/suburbs/vic/richmond"]');
  await ready(options+'[href="/suburbs/nsw/richmond"]');
  await page.waitForFunction(s=>document.activeElement===document.querySelector(s),{},search);
  await page.keyboard.press("Enter");
  await page.$eval(search,e=>e.select());
  await page.keyboard.sendCharacter("3138");
  await ready(options+'[href="/suburbs/vic/mooroolbark"]');
  await page.$eval(search,e=>e.select());
  await page.keyboard.sendCharacter("Cambridge Rd Mooroolbark");
  await ready(options+'[href*="street=CAMBRIDGE+ROAD"]');
  await page.click(options+'[href*="street=CAMBRIDGE+ROAD"]');
  await visible("276 matches");
  await goto("/suburbs/vic/mooroolbark?map=-37.79044,145.312523,18#properties");
  await ready(".su-property-map .leaflet-overlay-pane canvas[style*='pointer-events: none']");
  await visible("11,011 matches");
  await clickMap(".su-property-map",-37.79044,145.312523);
  await changed("selected",local);
  await ready(target+'[aria-pressed="true"]');
  await visible("9.73% slope");
  await page.waitForFunction(selector=>{
    const e=document.querySelector(selector);
    const b=e.getBoundingClientRect(),box=e.closest("ul").getBoundingClientRect();
    return b.top>=box.top-1 && b.bottom<=box.bottom+1;
  },{},target);
  await shot("pin-selection","#properties");
  await goto("/suburbs/vic/mooroolbark?map=-37.79035,145.312574,18#properties");
  await visible("parcel outlines in view");
  await clickMap(".su-property-map",-37.79029,145.31259);
  await changed("selected",local);
  await ready(target+'[aria-pressed="true"]');
  await visible("Local record 30286");
  await visible("Vicmap 201930557");
  await shot("parcel-selection","#properties");
  await goto("/suburbs");
  await visible("15,329 localities");
  await ready(".su-national canvas");
  await page.waitForFunction(()=>!document.querySelector(".su-progress"));
  await shot("national");
  await page.select('select[aria-label="State"]',"VIC");
  await page.select('select[aria-label="Colour by"]',"price");
  await page.type('[aria-label="Search suburbs"] input',"3138");
  await ready('a[href*="/suburbs/vic/mooroolbark"]');
  await visible("$880,000");
  await page.waitForFunction(()=>!document.querySelector(".su-progress"));
  await choose(".su-home .su-save button","Save search");
  await choose(".su-row button","");await choose(".su-masthead button","Compare");
  await page.type(".su-picker input","Docklands");
  await choose(".su-matches button","Docklands");
  await visible("Household income / week");
  await choose(".su-masthead button","Close comparison");
  await page.waitForFunction(()=>!!new URLSearchParams(location.search).get("map"));
  await clickMap(".su-national",-37.780578181,145.324861816);
  await changed("pick","21755");
  await ready('.su-chosen a[href*="/suburbs/vic/mooroolbark"]');
  await shot("boundary");
  await choose(".su-chosen a","Open suburb");
  await ready(".su-overview-map .su-local-name");
  await visible("12 observations");
  await visible("2.33% in one year");
  await shot("mooroolbark");
  await page.waitForSelector('option[value="CAMBRIDGE ROAD"]');
  await page.select('select[aria-label="Street"]',"CAMBRIDGE ROAD");
  await visible("276 matches");
  await page.type('input[aria-label="Search properties"]',"27");
  await ready(target);
  await page.click(target);
  await changed("selected",local);
  await visible("9.73% slope");
  await visible("35.2 m frontage");
  await visible("1,342.7 m² lot");
  await page.waitForFunction(()=>!!new URLSearchParams(location.search).get("map"));
  const position=new URL(page.url()).searchParams.get("map");
  await shot("selected","#properties");
  await page.reload({waitUntil:"domcontentloaded"});
  await visible("9.73% slope");
  await changed("map",position);
  await ready(target+'[aria-pressed="true"]');
  await choose(".su-selected a","Analyse property");
  await changed("addressUuid",local);
  await ready(".ex-suburb");
  await visible("27 Cambridge Road");
  await shot("explorer");
  await choose(".ex-suburb a","Mooroolbark");
  await changed("selected",local);await changed("street","CAMBRIDGE ROAD");await changed("map",position);
  await visible("9.73% slope");
  await choose(".su-selected a","Property report");
  await visible("Valuation unavailable");await visible("No authorised comparable transactions");
  await visible("Yarra Valley Water");await visible("Building coverage");await visible("99.94%");
  await visible("Modelled roof facets");await visible("2023");await visible("2025");
  await ready('.su-inspect .ex-plan[data-photo="true"]');
  await shot("report");
  await choose(".su-inspect button","Inspect in 3D");
  await ready("dialog[open] .studio-metrics");
  await ready('dialog[open] .studio-view[aria-busy="false"]');
  await page.waitForFunction(()=>["321.5","377.6"].every(measure=>document.querySelector("dialog[open] .studio-metrics").innerText.includes(measure)));
  await visible("11 roof faces");
  await shot("cambridge-3d");
  await page.click('button[title="Close Deep 3D Studio"]');
  await page.waitForSelector("dialog[open]",{hidden:true});
  await page.select(".su-light select","summer");
  await visible("Modelled on 15 January");
  await choose(".su-save button","Save property");
  await choose(".su-title button","Download");
  const file="addr-"+local+".html";
  for (let i=0;i<100 && !(await readdir(download)).includes(file);i++) await new Promise(done=>setTimeout(done,100));
  const report=await readFile(path.join(download,file),"utf8");
  assert.match(report,/15 January/);assert.match(report,/377.6 m²/);
  for (const [name,reading] of [["Roof peak height","4.8 m"],["Eave height","2.7 m"],["Mean pitch","31.6°"],
    ["Roof form","gabled"],["Roof material","terracotta"],["Roof model span","39.7 m × 20 m"]]) {
    assert.ok(report.includes("<dt>"+name+"</dt><dd>"+reading+"</dd>"),"Missing report measurement "+name);
  }
  assert.match(report,/9.73%/);assert.match(report,/Valuation unavailable/);assert.match(report,/Yarra Valley Water/);
  assert.doesNotMatch(report,/<(?:script|img|iframe|svg)|localhost|127\.0\.0\.1|data:image|privateEvidence|agentReviews/i);
  await goto("/suburbs?q=Richmond");
  await visible("Richmond");
  const duplicates=await page.$$eval(".su-row a",list=>list.filter(a=>a.innerText.startsWith("Richmond\n")).map(a=>a.getAttribute("href")));
  assert.ok(duplicates.some(p=>p.includes("/nsw/")) && duplicates.some(p=>p.includes("/vic/")));
  await goto("/suburbs/wa/perth");
  await visible("No property register is installed");
  await visible("No zone composition is available");
  await visible("No eligible official house price series");
  await shot("missing");
  await goto("/suburbs?q=zzzzwithoutmatches");
  await visible("No matching localities");await shot("empty");
  await width(390);
  await goto("/suburbs/vic/docklands?street=HARBOUR+ESPLANADE&q=1309#properties");
  await ready('[data-uuid="'+unit+'"]');
  await page.click('[data-uuid="'+unit+'"]');
  await visible("Unit 1309 241 Harbour Esplanade");
  await visible("540 at this pin");
  await page.reload({waitUntil:"domcontentloaded"});await changed("selected",unit);
  await ready('[data-uuid="'+unit+'"][aria-pressed=true]');
  await shot("docklands","#properties");
  await choose(".su-selected button","540 at this pin");
  await visible("540 matches");await changed("pin",unit);
  await page.click('button[aria-label="Next page"]');await changed("offset","30");await visible("31–60 of 540");
  await goto("/reports/"+unit);
  await visible("Unit 1309 241 Harbour Esplanade");
  await choose(".su-save button","Save property");
  await goto("/reports");await visible("27 Cambridge Road");await visible("Unit 1309");
  await ready(".su-compare-table");await visible("3138");
  await page.reload({waitUntil:"domcontentloaded"});await ready(".su-compare-table");await shot("shortlist");
  await goto("/suburbs");await ready(".su-national canvas");await page.waitForFunction(()=>!document.querySelector(".su-progress"));
  await shot("mobile");
  await width(320);await shot("narrow");
  await verifyFailures();
  assert.deepEqual(errors,[]);
  console.log("Verified national search, comparison, market, parcel, report, return state, unavailable layers, shared unit, saved searches and mobile layouts.",out);
} catch (error) {
  console.error(page.url(),errors,await page.evaluate(()=>document.body.innerText.slice(0,850)).catch(()=>""));
  await page.screenshot({path:path.join(out,"failure.png")}).catch(()=>{});
  throw error;
} finally {await browser.close();}
